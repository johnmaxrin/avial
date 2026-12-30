#include "analysis/devicePlan.h"
#include "analysis/bodyWrites.h"
#include "analysis/depGraph.h"
#include "analysis/ownershipPlan.h"
#include "analysis/scheduleAlias.h"
#include "analysis/scheduleObservations.h"
#include "includes/memrefLayout.h"
#include "includes/clusterConfig.h"
#include "libs/dhirGpuMemory.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "includes/mpiExchange.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::dhir {
namespace {
bool sameTile(const DeviceBinding &a, const DeviceBinding &b);

bool written(const TaskOpInfo &task, Value value) {
  return llvm::is_contained(task.writes, value) ||
         llvm::is_contained(task.capturedWrites, value);
}

static bool isConstantData(Value value) {
  SmallVector<Value> bases;
  return collectUnderlyingMemRefs(value, bases) &&
         llvm::all_of(bases, [](Value base) {
           auto get = base.getDefiningOp<memref::GetGlobalOp>();
           if (!get)
             return false;
           auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
               get, get.getNameAttr());
           return global && global.getConstant();
         });
}

// Whether `value` can only be (a view of) a buffer the program allocates.
static bool isAllocatedHere(Value value) {
  SmallVector<Value> bases;
  return collectUnderlyingMemRefs(value, bases) &&
         llvm::all_of(bases, [](Value base) {
           return base.getDefiningOp<memref::AllocOp>() ||
                  base.getDefiningOp<memref::AllocaOp>();
         });
}

// Whether the scf.for nest `op` writes every element of `buffer`, by a store at
// the nest's induction variables.
static bool overwritesBuffer(Operation &op, Value buffer) {
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!isa<scf::ForOp>(op) || !type || !type.hasStaticShape() ||
      getContiguity(type) != Contiguity::Contiguous)
    return false;
  return op
      .walk([&](memref::StoreOp store) {
        if (store.getMemRef() != buffer)
          return WalkResult::advance();
        // The size of the buffer's dimension each loop runs over.
        llvm::SmallDenseMap<Value, int64_t> sizes;
        for (auto [index, size] :
             llvm::zip_equal(store.getIndices(), type.getShape()))
          if (!sizes.try_emplace(index, size).second)
            return WalkResult::advance();
        for (Operation *parent = store->getParentOp();;
             parent = parent->getParentOp()) {
          auto loop = dyn_cast<scf::ForOp>(parent);
          if (!loop || loop.getUnsignedCmp())
            return WalkResult::advance();
          std::optional<int64_t> lower =
              getConstantIntValue(loop.getLowerBound());
          std::optional<int64_t> upper =
              getConstantIntValue(loop.getUpperBound());
          std::optional<int64_t> step = getConstantIntValue(loop.getStep());
          if (!lower || !upper || !step || *lower >= *upper)
            return WalkResult::advance();
          if (auto it = sizes.find(loop.getInductionVar()); it != sizes.end()) {
            if (*lower != 0 || *upper != it->second || *step != 1)
              return WalkResult::advance();
            sizes.erase(it);
          }
          if (parent == &op)
            break;
        }
        return sizes.empty() ? WalkResult::interrupt() : WalkResult::advance();
      })
      .wasInterrupted();
}

// The store of a loop nest that writes one value to every element of a buffer
// and does nothing else; else null.
static memref::StoreOp getFillStore(Operation &op) {
  Operation *current = &op;
  while (auto loop = dyn_cast<scf::ForOp>(current)) {
    if (loop.getNumResults() != 0 ||
        !llvm::hasNItems(*loop.getBody(), 2)) // and the scf.yield
      return nullptr;
    current = &loop.getBody()->front();
  }
  auto store = dyn_cast<memref::StoreOp>(current);
  return store && current != &op &&
                 !op.isAncestor(
                     store.getValue().getParentRegion()->getParentOp()) &&
                 overwritesBuffer(op, store.getMemRef())
             ? store
             : nullptr;
}

// Whether GPU tasks use `root`, or views of it, and whatever is copied into it
// comes from a buffer of the program: the caller's data are on the host.
static bool isFilledForDevice(Value root) {
  bool usedByTask = false;
  SmallVector<Value> values{root};
  while (!values.empty()) {
    Value value = values.pop_back_val();
    for (Operation *user : value.getUsers()) {
      if (auto view = dyn_cast<ViewLikeOpInterface>(user))
        values.append(view->result_begin(), view->result_end());
      auto copy = dyn_cast<memref::CopyOp>(user);
      if (copy && copy.getTarget() == value &&
          !isAllocatedHere(copy.getSource()))
        return false;
      auto task = dyn_cast<TaskOp>(user);
      if (!task)
        task = user->getParentOfType<TaskOp>();
      auto target =
          task ? task->getAttrOfType<TargetDeviceSpecAttr>("target") : nullptr;
      usedByTask |= target && deviceHasGpus(target);
    }
  }
  return usedByTask;
}

// The overwrittenOutputs attribute is deliberately irrelevant here. The
// importer has reconstructed actual reads and complete stores, including
// holes, captures and mapped tails, from this revision of the payload.
int32_t taskAccess(const TaskOpInfo &task, Value v) {
  if (!written(task, v))
    return DHIR_GPU_READ | (isConstantData(v) ? DHIR_GPU_CONSTANT : 0);
  return DHIR_GPU_WRITE |
         (needsInitialContents(task, v) ? DHIR_GPU_READ : DHIR_GPU_OVERWRITE);
}

HostPlan hostPlan(Operation *op, const TaskOpInfo *task) {
  HostPlan result;
  if (task) {
    if (task->touchesUnknownMemory) {
      result.sync = true;
      return result;
    }
    llvm::SetVector<Value> buffers;
    for (Value v :
         llvm::concat<const Value>(task->reads, task->capturedReads,
                                   task->writes, task->capturedWrites))
      if (isa<BaseMemRefType>(v.getType()))
        buffers.insert(v);
    for (Value v : buffers) {
      int32_t access = taskAccess(*task, v);
      if (access & DHIR_GPU_CONSTANT)
        continue;
      auto type = dyn_cast<MemRefType>(v.getType());
      if (!type || getContiguity(type) != Contiguity::Contiguous)
        access &= ~DHIR_GPU_OVERWRITE;
      result.uses.emplace_back(v, access);
    }
    // Preserve aliasing inputs before invalidating a fully written output.
    std::stable_partition(result.uses.begin(), result.uses.end(),
                          [](auto use) { return use.second & DHIR_GPU_READ; });
    return result;
  }
  // A for loop can reuse its stack addresses on the next iteration. A
  // nested branch can hide the allocation from the yield's SSA scope, so
  // finish outstanding device writes before the stack frame expires.
  if (isa<scf::YieldOp>(op) && isa<scf::ForOp>(op->getParentOp())) {
    auto *loop = op->getParentOp();
    result.sync = loop->walk([&](memref::AllocaOp alloc) {
                        return alloc->getParentWithTrait<
                                   OpTrait::AutomaticAllocationScope>() == loop
                                   ? WalkResult::interrupt()
                                   : WalkResult::advance();
                      })
                      .wasInterrupted();
    return result;
  }
  if (auto free = dyn_cast<memref::DeallocOp>(op)) {
    result.discard = free.getMemref();
    return result;
  }
  SmallVector<Value> reads, writes;
  if (!collectMemoryEffects(op, reads, writes, result.sync) || result.sync)
    return result;
  llvm::SetVector<Value> used(reads.begin(), reads.end());
  used.insert(writes.begin(), writes.end());
  for (Value v : used) {
    int32_t access = llvm::is_contained(reads, v) ? DHIR_GPU_READ : 0;
    if (llvm::is_contained(writes, v)) {
      if (!access && overwritesBuffer(*op, v))
        access |= DHIR_GPU_OVERWRITE;
      if (isAllocatedHere(v))
        access |= DHIR_GPU_PAGEABLE;
      access |= DHIR_GPU_WRITE;
    } else if (isConstantData(v))
      continue;
    result.uses.emplace_back(v, access);
  }
  if (auto store = getFillStore(*op)) {
    auto type = cast<MemRefType>(store.getMemRef().getType());
    Value root = uniqueBufferBase(store.getMemRef());
    if (!type.getMemorySpace() &&
        (type.getElementType().isF32() ||
         type.getElementType().isInteger(32)) &&
        root && isAllocatedHere(root) && isFilledForDevice(root))
      result.fill = store;
  }
  return result;
}

// A statically nonempty output is sufficient to run the task. A static
// zero on any axis makes that output empty, even with dynamic other axes.
bool requiresWorkGuard(const TaskOpInfo &task) {
  return task.capturedWrites.empty() && !task.writes.empty() &&
         llvm::all_of(task.writes, [](Value v) {
           auto type = cast<MemRefType>(v.getType());
           return !type.hasStaticShape() ||
                  llvm::is_contained(type.getShape(), 0);
         });
}

bool firstElementCompatible(MemRefType type, int64_t bytes) {
  if (!type.hasStaticShape() || llvm::is_contained(type.getShape(), 0) ||
      getContiguity(type) != Contiguity::Contiguous)
    return false;
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset)) && offset >= 0 &&
         offset <= INT64_MAX / bytes - type.getNumElements();
}

// Validate static products before any contiguity or descriptor arithmetic.
FailureOr<int64_t> elementSize(const TaskOpInfo &task, MemRefType type) {
  if (!type || type.getMemorySpace())
    return task.op->emitOpError(
        "expected a ranked host memref for GPU staging");
  auto bytes =
      getElementBytes(task.op, task.op->getLoc(), type.getElementType());
  if (failed(bytes))
    return failure();
  if (*bytes <= 0)
    return task.op->emitOpError("invalid device element size");
  int64_t size = *bytes;
  for (int64_t n : llvm::reverse(type.getShape()))
    if (!ShapedType::isDynamic(n) && llvm::MulOverflow(size, n, size))
      return task.op->emitOpError("GPU staging size overflows int64 for ")
             << type;
  return *bytes;
}
} // namespace

void planHostAccess(const DependencyGraph &graph, HostPlans &plans) {
  for (const auto &[block, events] : graph.blocks) {
    for (auto event : events)
      if (event.kind == ScheduleEvent::Serial)
        plans.try_emplace(event.op, hostPlan(event.op, nullptr));
    if (isa<scf::ForOp>(block->getParentOp())) {
      Operation *end = block->getTerminator();
      plans.try_emplace(end, hostPlan(end, nullptr));
    }
  }
  for (const auto &task : graph.tasks)
    if (!task.isGPU())
      plans.try_emplace(task.op, hostPlan(task.op, &task));
}

FailureOr<DevicePlan> planDevice(const TaskOpInfo &task) {
  if (!task.isGPU())
    return task.op->emitOpError("expected a GPU task for device planning");
  DevicePlan plan;
  plan.node = task.node;
  if (requiresWorkGuard(task))
    plan.work.assign(task.writes.begin(), task.writes.end());

  llvm::SetVector<Value> values;
  for (Value value : llvm::concat<const Value>(
           task.writes, task.reads, task.capturedReads, task.capturedWrites))
    if (isa<BaseMemRefType>(value.getType()))
      values.insert(value);
  for (Value value : values) {
    auto type = dyn_cast<MemRefType>(value.getType());
    auto bytes = elementSize(task, type);
    if (failed(bytes))
      return failure();
    auto host = type.getLayout().isIdentity() ? HostTransfer::Direct
                : firstElementCompatible(type, *bytes)
                    ? HostTransfer::FirstElement
                    : HostTransfer::Pack;
    auto dense = MemRefType::get(type.getShape(), type.getElementType());
    int32_t access = taskAccess(task, value);
    plan.buffers.push_back({value, dense, host, *bytes, access,
                            bool(access & DHIR_GPU_READ),
                            written(task, value)});
    // Share an exact read-only tile within this launch, even on the first
    // launch of a chain. The owning slot may later inherit a current copy.
    auto &dst = plan.buffers.back();
    if (!dst.upload || dst.download)
      continue;
    for (auto [i, owner] : llvm::enumerate(ArrayRef(plan.buffers).drop_back()))
      if (owner.upload && !owner.download && sameTile(owner, dst)) {
        dst.readAlias = i;
        dst.upload = false;
        break;
      }
  }
  return plan;
}

bool isDeviceProjection(Operation *op) {
  return isa<memref::SubViewOp, memref::CastOp>(op) && isPure(op);
}

namespace {
// Only carry exact physical tiles to the next launch. Since every retained
// slot replaces an allocation of the same dense type, and all other slots
// are released first, the peak cannot exceed task-at-a-time staging.
bool sameTile(const DeviceBinding &a, const DeviceBinding &b) {
  if ((a.host == HostTransfer::Pack) != (b.host == HostTransfer::Pack) ||
      a.deviceType != b.deviceType || !a.deviceType.hasStaticShape() ||
      llvm::is_contained(a.deviceType.getShape(), 0))
    return false;
  if (a.value == b.value)
    return true;
  auto x = getStaticViewLayout(a.value), y = getStaticViewLayout(b.value);
  return x && y && x->base == y->base && x->offset == y->offset &&
         x->shape == y->shape && x->strides == y->strides;
}

// One node can keep a copy across a level boundary only if nothing on that
// path can observe or change it between the two launches. The other nodes'
// local CPU or GPU work executes in mutually exclusive rank arms.
struct LaunchEdge {
  size_t source;
  SmallVector<Operation *> setup;
};
using LaunchEdges = DenseMap<size_t, LaunchEdge>;

LaunchEdges launchEdges(const DependencyGraph &graph,
                        const VerifiedSchedule &schedule,
                        const ScheduleObservations &inventory) {
  LaunchEdges edges;
  for (const auto &[block, events] : graph.blocks) {
    DenseMap<unsigned, size_t> last;
    SmallVector<Operation *> setup;
    for (const auto &event : events) {
      if (event.kind != ScheduleEvent::Level) {
        if (event.kind == ScheduleEvent::Serial && !last.empty() &&
            isDeviceProjection(event.op)) {
          setup.push_back(event.op);
          continue;
        }
        last.clear();
        setup.clear();
        continue;
      }
      auto &level = graph.levels[event.index];
      auto &inputs = schedule.levelInputs(level.front(), false);
      bool barrier = !inputs.acquire.empty();
      bool publishes = false;
      DenseMap<unsigned, size_t> byNode;
      DenseSet<unsigned> multiple;
      for (size_t id : level) {
        auto &task = graph.tasks[id];
        // Reuse emits the next launch in its predecessor's rank arm. No
        // launch in this level may move ahead of a collective entry vote.
        barrier |= !schedule.checksFor(task.op).empty() ||
                   !schedule.inputHalos(task.op).empty();
        for (const auto &[i, r] :
             llvm::enumerate(inventory.regions.find(task.op)->second)) {
          auto &action = schedule.lookup(task, i);
          // Root-visible results on a single owner can have an empty
          // exchange. Preserve their host write-back and keep the device
          // copy for the next launch. Every real exchange is a boundary.
          publishes |= action.exitLoop || action.broadcastOnAlias ||
                       (!action.local() &&
                        (!action.exactViews || !action.transfers.empty()));
          barrier |=
              r.axis >= 0 &&
              (!isa<Attribute>(r.start) || !isa<Attribute>(r.end) ||
               cast<MemRefType>(r.logical.getType()).isDynamicDim(r.axis));
        }
        if (!byNode.try_emplace(task.node, id).second)
          multiple.insert(task.node);
      }
      DenseMap<unsigned, size_t> pending;
      for (auto [node, id] : byNode) {
        auto &task = graph.tasks[id];
        auto *device = schedule.device(task.op);
        if (!device || !device->work.empty() || task.touchesUnknownMemory ||
            !task.capturedWrites.empty() || multiple.contains(node))
          continue;
        auto it = last.find(node);
        if (!barrier && it != last.end())
          edges.try_emplace(id, LaunchEdge{it->second, setup});
        // A released input may have rebound a peer's host view. Only node
        // zero is guaranteed never to use those private snapshots.
        if (!publishes && (!node || inputs.release.empty()))
          pending[node] = id;
      }
      last.swap(pending);
      setup.clear();
    }
  }
  return edges;
}

// A read-only device snapshot becomes stale if any other slot might have
// written its bytes. A writer itself needs the same exclusion for a unique
// reaching version. Unknown relationships keep the host round trip.
bool current(const DependencyGraph &graph, AliasAnalysis &aliases,
             const TaskOpInfo &task, const DeviceBinding &binding) {
  for (Value out : task.writes)
    if (out != binding.value && !disjointStaticSubviews(out, binding.value) &&
        !graph.guards.provesSeparated(aliases, task.op, binding.value, out))
      return false;
  return true;
}

// A current host copy is unnecessary only when every possible remaining
// observer receives this version from the carried slot, or a verified full
// store replaces it in the next launch. Keep caller-visible destinations.
bool discharged(const DependencyGraph &graph, const VerifiedSchedule &plan,
                const ScheduleObservations &inventory, Operation *scope,
                const TaskOpInfo &task, unsigned index,
                const TaskOpInfo &consumer, AliasAnalysis &aliases) {
  auto &source = plan.device(task.op)->buffers[index];
  auto &next = *plan.device(consumer.op);
  Value base = uniqueBufferBase(source.value);
  // planDevice binds writes first, but verification must not assume the
  // slot order. A host delivery floor remains in force with no MPI peers.
  for (auto [i, out] : llvm::enumerate(task.writes))
    if (source.value == out && !plan.lookup(task, i).local())
      return false;
  if (!base || !isPrivateAllocation(base, scope) ||
      nearestEnclosingSerialLoop(task.op))
    return false;
  bool replaced = false;
  for (auto &other : next.buffers) {
    if (other.fromPrevious == index) {
      // An in-place update reads the old tile through this very slot. A
      // complete store then leaves the successor responsible for the new
      // version. Still check independently staged aliases below.
      replaced |= sameTile(source, other) &&
                  llvm::is_contained(consumer.fullyWritten, other.value);
      continue;
    }
    if ((other.readAlias && *other.readAlias < next.buffers.size() &&
         next.buffers[*other.readAlias].fromPrevious == index) ||
        disjointStaticSubviews(source.value, other.value) ||
        graph.guards.provesSeparated(aliases, consumer.op, source.value,
                                     other.value))
      continue;
    if (needsInitialContents(consumer, other.value))
      return false;
    replaced |= written(consumer, other.value) && sameTile(source, other);
  }
  if (replaced)
    return true;
  bool needed = false;
  inventory.forPotentialUses(base, [&](const BufferObservation &use) {
    if (use.kind == BufferObservation::Release || use.op == task.op ||
        use.op == consumer.op || precedesVersion(task.op, use.op) ||
        disjointStaticSubviews(source.value, use.view))
      return;
    needed = true;
  });
  return !needed;
}
} // namespace

void planDeviceReuse(const DependencyGraph &graph, const VerifiedSchedule &plan,
                     const ScheduleObservations &inventory, Operation *scope,
                     DenseMap<Operation *, DevicePlan> &devices) {
  AliasAnalysis aliases(scope);
  aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
  auto edges = launchEdges(graph, plan, inventory);
  // Process in launch order so a reused read-only slot can feed another
  // launch without accidentally extending the lifetime of a read alias.
  for (const auto &level : graph.levels)
    for (size_t id : level) {
      auto found = edges.find(id);
      if (found == edges.end())
        continue;
      auto &edge = found->second;
      auto &task = graph.tasks[edge.source];
      auto &consumer = graph.tasks[id];
      auto &before = devices.find(task.op)->second;
      auto &after = devices.find(consumer.op)->second;
      for (auto &dst : after.buffers) {
        if (!dst.upload)
          continue;
        for (auto [i, src] : llvm::enumerate(before.buffers)) {
          if (src.retain || src.readAlias || !sameTile(src, dst) ||
              !current(graph, aliases, task, src))
            continue;
          src.retain = true;
          dst.fromPrevious = i;
          dst.upload = false;
          break;
        }
      }
      if (!llvm::any_of(before.buffers, [](auto &b) { return b.retain; }))
        continue;
      before.next = id;
      after.previous = edge.source;
      after.setup = std::move(edge.setup);
      for (auto [i, src] : llvm::enumerate(before.buffers))
        if (src.retain && src.download &&
            discharged(graph, plan, inventory, scope, task, i, consumer,
                       aliases))
          src.download = false;
    }
}

static LogicalResult verifyDevice(const TaskOpInfo &task,
                                  const DevicePlan &plan) {
  if (!task.isGPU() || plan.node != task.node)
    return task.op->emitOpError("device plan names the wrong executor");
  if (task.conflictingDeviceRead)
    return task.conflictingDeviceRead->emitOpError(
        "GPU staging separates overlapping views of a write and later read");
  if (requiresWorkGuard(task) ? !llvm::equal(task.writes, plan.work)
                              : !plan.work.empty())
    return task.op->emitOpError("incorrect GPU launch predicate");
  // Reconstruct the required bindings independently of the order chosen
  // for allocation. A scalar is passed by value, never staged as a buffer.
  DenseSet<Value> required;
  for (const auto *list :
       {&task.reads, &task.writes, &task.capturedReads, &task.capturedWrites})
    for (Value value : *list)
      if (isa<BaseMemRefType>(value.getType()))
        required.insert(value);
  for (const DeviceBinding &binding : plan.buffers) {
    if (!required.erase(binding.value))
      return task.op->emitOpError("duplicate or unrelated GPU buffer binding");
    auto type = dyn_cast<MemRefType>(binding.value.getType());
    auto bytes = elementSize(task, type);
    if (failed(bytes))
      return failure();
    if (binding.access != taskAccess(task, binding.value) ||
        binding.deviceType !=
            MemRefType::get(type.getShape(), type.getElementType()) ||
        binding.elementBytes != *bytes ||
        (binding.host == HostTransfer::Direct &&
         !type.getLayout().isIdentity()) ||
        (binding.host == HostTransfer::FirstElement &&
         !firstElementCompatible(type, *bytes)))
      return task.op->emitOpError("invalid GPU staging layout for ") << type;
    if (!binding.upload && !binding.fromPrevious && !binding.readAlias &&
        needsInitialContents(task, binding.value))
      return task.op->emitOpError(
          "GPU read or partial write lacks initial contents");
    if (binding.download && !written(task, binding.value))
      return task.op->emitOpError("GPU write-back disagrees with task effects");
  }
  if (!required.empty())
    return task.op->emitOpError(
        "missing GPU binding for an operand or capture");
  return success();
}

// Replay lifetime edges separately from the choice to retain a tile. Every
// retained allocation has exactly one owner at a time, and every missing
// upload has a matching current source. Recheck dropped write-backs against
// actual uses after planning the entire chain.
LogicalResult verifyDevices(const DependencyGraph &graph,
                            const VerifiedSchedule &plan,
                            const ScheduleObservations &inventory,
                            Operation *scope) {
  if (llvm::none_of(graph.tasks, [](auto &task) { return task.isGPU(); }))
    return success();
  AliasAnalysis aliases(scope);
  aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
  auto checkHost = [&](Operation *op, const TaskOpInfo *task) -> LogicalResult {
    const auto *access = plan.hostPlan(op);
    if (!access || !(*access == hostPlan(op, task)))
      return op->emitOpError(
          "host accesses disagree with current GPU bindings");
    return success();
  };
  for (const auto &[block, events] : graph.blocks) {
    for (auto event : events)
      if (event.kind == ScheduleEvent::Serial &&
          failed(checkHost(event.op, nullptr)))
        return failure();
    if (isa<scf::ForOp>(block->getParentOp()) &&
        failed(checkHost(block->getTerminator(), nullptr)))
      return failure();
  }
  auto allowed = launchEdges(graph, plan, inventory);
  for (auto [id, task] : llvm::enumerate(graph.tasks)) {
    auto *device = plan.device(task.op);
    if (!task.isGPU() && !device) {
      if (failed(checkHost(task.op, &task)))
        return failure();
      continue;
    }
    if (!device)
      return task.op->emitOpError("missing GPU launch plan");
    if (failed(verifyDevice(task, *device)))
      return failure();
    if (device->previous) {
      if (!plan.checksFor(task.op).empty())
        return task.op->emitOpError("GPU launch precedes its entry vote");
      auto edge = allowed.find(id);
      if (edge == allowed.end() || edge->second.source != *device->previous ||
          device->setup != edge->second.setup ||
          plan.device(graph.tasks[*device->previous].op)->next != id)
        return task.op->emitOpError("GPU reuse crosses a schedule boundary");
    } else if (!device->setup.empty() ||
               llvm::any_of(device->buffers, [](auto &slot) {
                 return slot.fromPrevious.has_value();
               }))
      return task.op->emitOpError("GPU binding has no preceding launch");
    for (auto [i, slot] : llvm::enumerate(device->buffers)) {
      if (!slot.readAlias)
        continue;
      unsigned owner = *slot.readAlias;
      if (owner >= i || slot.upload || slot.fromPrevious || slot.retain ||
          written(task, slot.value) || device->buffers[owner].readAlias ||
          (!device->buffers[owner].upload &&
           !device->buffers[owner].fromPrevious) ||
          written(task, device->buffers[owner].value) ||
          !sameTile(device->buffers[owner], slot))
        return task.op->emitOpError("invalid shared GPU read binding");
    }
    DenseSet<unsigned> used;
    const TaskOpInfo *consumer = nullptr;
    if (device->next) {
      auto edge = allowed.find(*device->next);
      if (edge == allowed.end() || edge->second.source != id)
        return task.op->emitOpError("invalid GPU reuse destination");
      consumer = &graph.tasks[*device->next];
      auto *next = plan.device(consumer->op);
      if (!next || next->previous != id)
        return task.op->emitOpError("inconsistent GPU allocation lifetime");
      for (auto &dst : next->buffers) {
        if (!dst.fromPrevious)
          continue;
        auto index = *dst.fromPrevious;
        if (dst.upload || index >= device->buffers.size() ||
            !used.insert(index).second ||
            !sameTile(device->buffers[index], dst) ||
            !current(graph, aliases, task, device->buffers[index]))
          return consumer->op->emitOpError("invalid or stale GPU tile");
      }
      if (used.empty())
        return task.op->emitOpError("empty GPU reuse edge");
    }
    for (auto [index, src] : llvm::enumerate(device->buffers)) {
      if (src.retain != used.contains(index))
        return task.op->emitOpError(
            "dangling or prematurely freed GPU allocation");
      if (written(task, src.value) && !src.download &&
          (!src.retain || !consumer ||
           !discharged(graph, plan, inventory, scope, task, index, *consumer,
                       aliases)))
        return task.op->emitOpError("GPU write-back has an uncovered observer");
    }
  }
  return success();
}

void printDevice(const TaskOpInfo &task, size_t id, const DevicePlan &plan,
                 llvm::raw_ostream &os) {
  os << "device node=" << plan.node
     << " guard=" << (plan.work.empty() ? "rank" : "rank-and-nonempty")
     << " task=" << id << " group=" << task.group << '\n';
  for (auto [i, buffer] : llvm::enumerate(plan.buffers)) {
    os << "  binding=" << i << " type=" << buffer.deviceType << " host="
       << (buffer.host == HostTransfer::Direct         ? "direct"
           : buffer.host == HostTransfer::FirstElement ? "offset"
                                                       : "pack")
       << " upload=" << buffer.upload << " download=" << buffer.download;
    if (buffer.fromPrevious)
      os << " reuse-task=" << *plan.previous
         << " slot=" << *buffer.fromPrevious;
    if (buffer.readAlias)
      os << " shared-read=" << *buffer.readAlias;
    if (buffer.retain)
      os << " retain-until-task=" << *plan.next;
    if (written(task, buffer.value) && !buffer.download)
      os << " writeback=private-discharge";
    os << " bytes=";
    if (buffer.deviceType.hasStaticShape()) {
      // The layout check proved every suffix product representable.
      int64_t bytes = buffer.elementBytes;
      for (auto extent : llvm::reverse(buffer.deviceType.getShape()))
        bytes *= extent;
      os << bytes;
    } else
      os << "dynamic";
    os << '\n';
  }
}
} // namespace mlir::dhir
