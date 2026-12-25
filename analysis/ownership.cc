#include "analysis/ownershipPlan.h"
#include "analysis/bufferDemand.h"
#include "analysis/scheduleAlias.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
namespace {
inline bool sameGroup(const TaskOpInfo &a, const TaskOpInfo &b) {
  return a.shardGroup && b.shardGroup && a.shardGroup == b.shardGroup &&
         a.repId == b.repId && a.emissionGroup == b.emissionGroup &&
         a.op->getBlock() == b.op->getBlock();
}

// Indexed on one verified schedule revision. The conservative ownership
// decision and the backward demand analysis consume the same observations.
class ShardOwnership {
  const DependencyGraph &graph;
  const ShardRegions &regions;
  DenseMap<Value, SmallVector<Operation *>> serialReaders;
  DenseMap<std::pair<int64_t, Attribute>, const TaskOpInfo *> owners;
  DenseMap<Operation *, SmallVector<Value>> observations;
  DenseMap<Value, SmallVector<std::pair<const TaskOpInfo *, Value>>> readers;

public:
  ShardOwnership(const DependencyGraph &graph, const ShardRegions &regions,
                 const ShardAccesses &accesses);
  ArrayRef<Value> observedBy(Operation *task) const {
    auto it = observations.find(task);
    return it == observations.end() ? ArrayRef<Value>() : it->second;
  }
  bool covers(const TaskOpInfo &producer, unsigned index,
              const TaskOpInfo &consumer, Value view) const;
  OutputOwnership decide(const TaskOpInfo &producer, unsigned index,
                         int64_t axis) const;
};

// Returns the enclosing ScheduleOp or FuncOp defining the compiled scope.
// Values escaping this boundary belong to the caller.
inline mlir::Operation *enclosingCompiledUnit(mlir::Operation *op) {
  for (mlir::Operation *p = op; p; p = p->getParentOp())
    if (mlir::isa<mlir::dhir::ScheduleOp, mlir::func::FuncOp>(p))
      return p;
  return nullptr;
}

// Checks whether `base` (or an alias) is referenced after `loop` finishes
// execution. Post-loop deferred synchronizations can omit broadcasts if no
// surviving readers exist following loop completion. Conservatively returns
// true if the loop is nested in a recurring region or if any subsequent
// operation references the base allocation.
bool hasReaderAfterLoop(mlir::Operation *loop, mlir::Value base) {
  if (!loop || !base)
    return true;
  mlir::Operation *unit = enclosingCompiledUnit(loop);
  // Inspect successors both inside the selected arm and after its join.
  // An enclosing loop or unknown control flow can revisit an earlier read.
  for (Operation *anchor = loop; anchor && anchor != unit;
       anchor = anchor->getParentOp()) {
    Operation *parent = anchor->getParentOp();
    if (!parent || (parent != unit && !isa<scf::IfOp, DisjointOp>(parent)))
      return true;
    for (Operation *next = anchor->getNextNode(); next;
         next = next->getNextNode()) {
      auto result = next->walk([&](Operation *op) {
        for (Value operand : op->getOperands())
          if (isa<MemRefType>(operand.getType()) &&
              uniqueBufferBase(operand) == base &&
              (opReadsMemref(op, operand) || isa<memref::DeallocOp>(op)))
            return WalkResult::interrupt();
        return WalkResult::advance();
      });
      if (result.wasInterrupted())
        return true;
    }
  }
  return !unit;
}

// Task identities are unique per verified group and logical placement.
// Writes count as reads until a full overwrite has been proved. Otherwise
// conditional updates and RMWs can transport stale cells from a new owner.
ShardOwnership::ShardOwnership(const DependencyGraph &graph,
                               const ShardRegions &regions,
                               const ShardAccesses &accesses)
    : graph(graph), regions(regions) {
  if (!graph.tasks.empty()) {
    auto *scope = ownershipScope(graph.tasks.front().op);
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (isa<TaskOp>(op))
        return WalkResult::skip();
      for (Value operand : op->getOperands())
        if (isa<MemRefType>(operand.getType()) && opReadsMemref(op, operand))
          serialReaders[uniqueBufferBase(operand)].push_back(op);
      return WalkResult::advance();
    });
  }
  for (const auto &task : graph.tasks) {
    owners.try_emplace(std::make_pair(task.repId, taskPlacement(task.op)),
                       &task);
    llvm::SetVector<Value> seen;
    for (Value value : task.reads)
      if (isa<BaseMemRefType>(value.getType()))
        seen.insert(value);
    for (Value value : task.writes)
      seen.insert(value);
    for (Value value : task.reduceTargets)
      seen.insert(value);
    for (Value value : task.capturedReads)
      seen.insert(value);
    for (const auto &access : accesses.find(task.op)->second)
      if (!access.isWrite)
        seen.insert(resolveTaskOperand(cast<TaskOp>(task.op), access.memref));
    for (Value view : seen) {
      observations[task.op].push_back(view);
      readers[uniqueBufferBase(view)].push_back({&task, view});
    }
  }
}

// A whole logical operand may itself be a subview. Only the owner's interval
// within it can establish containment. For a physical output slice we can also
// prove a consumer's narrower region directly.
bool ShardOwnership::covers(const TaskOpInfo &producer, unsigned index,
                            const TaskOpInfo &consumer, Value view) const {
  auto *owner = owners.lookup({producer.repId, taskPlacement(consumer.op)});
  if (!owner || !sameGroup(*owner, producer))
    return false;
  const auto &outputs = regions.find(owner->op)->second;
  if (index >= outputs.size() || outputs[index].axis < 0)
    return false;
  const auto &region = outputs[index];
  if (region.sliced())
    return shardRegionContains(region.written, view).isProven();
  return matchesShardSlice(region, view);
}

OutputOwnership ShardOwnership::decide(const TaskOpInfo &producer,
                                       unsigned writeIndex,
                                       int64_t partitionDim) const {
  OutputOwnership decision;
  decision.partitionDim = partitionDim;
  auto *producerOp = producer.op;
  Value base = uniqueBufferBase(producer.actualBuffer[writeIndex]);
  if (!base || partitionDim < 0) {
    decision.reason = "unknown output storage or axis";
    return decision;
  }

  bool anySameOwner = false, anyCrossOwner = false;
  // Alias hazards between distinct bases are accounted for in planShards
  // (strict schedule refreshes or a checked guard). Unknown bases still count.
  for (Value key : {base, Value()}) {
    auto uses = readers.find(key);
    if (uses == readers.end())
      continue;
    for (auto [consumer, view] : uses->second) {
      if (sameGroup(producer, *consumer) ||
          precedesVersion(producerOp, consumer->op))
        continue;
      if (!key || !covers(producer, writeIndex, *consumer, view)) {
        anyCrossOwner = true;
        break;
      }
      anySameOwner = true;
    }
  }
  // A reader that runs outside every task sees the whole buffer.
  bool undistributed = false;
  auto *scope = ownershipScope(producerOp);
  for (Value key : {base, Value()}) {
    auto it = serialReaders.find(key);
    if (it == serialReaders.end())
      continue;
    undistributed |= llvm::any_of(it->second, [&](Operation *observer) {
      return !precedesVersion(producerOp, observer) &&
             !inMutuallyExclusiveRankAgreedBranch(producerOp, observer, scope,
                                                  &graph);
    });
  }

  const bool inSerialLoop = nearestEnclosingSerialLoop(producerOp) != nullptr;

  // Ghost rows are an input action planned by ResidentStencilPlan. Output
  // visibility follows exactly the same rule for stencil and ordinary tasks.
  if (anyCrossOwner || undistributed) {
    decision.kind = OwnershipKind::MaterializeOnAllRanks;
    decision.needsRootGather = true;
    decision.needsAllRanksBroadcast = true;
    decision.reason =
        undistributed ? "read by undistributed code; materialize on all ranks"
                      : "read whole / cross-owner by a later task; materialize "
                        "on all ranks";
    return decision;
  }

  if (anySameOwner && inSerialLoop) {
    // Every consumer reads exclusively this rank's local slab along the same
    // dimension, and the producer sits inside a serial loop that updates the
    // buffer on subsequent timesteps. Shards can safely remain local.
    decision.kind = OwnershipKind::RetainOwnedShard;
    decision.needsRootGather = false;
    decision.needsAllRanksBroadcast = false;
    decision.reason = "loop-carried intermediate read only as a same-"
                      "owner shard; retain owned slab";
    return decision;
  }

  // Same-owner slab read outside an iterative loop, or terminal output without
  // subsequent consumers: assemble on root to ensure external visibility.
  // (Broadcast follows only if needBroadcast is set, matching existing
  // behavior.)
  decision.kind = OwnershipKind::MaterializeOnRoot;
  decision.needsRootGather = true;
  decision.needsAllRanksBroadcast = false;
  decision.reason =
      anySameOwner
          ? "same-owner shard read outside a serial loop; assemble on root"
          : "no later reader (terminal/observable output); assemble on root";
  return decision;
}

} // namespace

class OwnershipTransferPlan::Builder {
  struct Observation {
    Value buffer;
    const TaskOpInfo *task = nullptr;
    bool release = false;
    Operation *op = nullptr;
  };
  const DependencyGraph &graph;
  Operation *scope;
  OwnershipTransferPlan plan;
  bool print;
  DemandEvents events;
  SmallVector<Observation> observations;

  static Value baseOf(Value value) {
    return value ? uniqueBufferBase(value) : Value();
  }
  static int64_t partitionDim(const TaskOpInfo &task, unsigned index) {
    auto dims =
        task.op->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
    return dims && index < dims.size() ? dims[index] : -1;
  }
  static bool ordinary(const TaskOpInfo &task) {
    return task.shardGroup && !task.op->hasAttr("stencil") &&
           !task.op->hasAttr("partialReduce");
  }
  static bool outsideLoops(Operation *op, Operation *scope) {
    for (Operation *p = op->getParentOp(); p && p != scope;
         p = p->getParentOp())
      if (!isa<scf::IfOp, DisjointOp>(p))
        return false;
    return scope->isAncestor(op);
  }
  static bool isLoopLocalPrivate(Operation *taskOp, Value base,
                                 Operation *scope) {
    Operation *def = base ? base.getDefiningOp() : nullptr;
    if (!def || !isa<memref::AllocOp, memref::AllocaOp>(def))
      return false;
    Operation *allocParent = def->getParentOp();
    if (!allocParent || allocParent == scope || !scope->isAncestor(allocParent))
      return false;
    for (Operation *p = taskOp->getParentOp(); p && p != allocParent;
         p = p->getParentOp())
      if (!isa<scf::IfOp, DisjointOp>(p))
        return false;
    return allocParent->isAncestor(taskOp);
  }
  void add(Operation *op, Value buffer, const TaskOpInfo *task = nullptr,
           bool release = false) {
    events[op].push_back(observations.size());
    observations.push_back({buffer, task, release, op});
  }

  // True if base is allocated inside bound and never escapes via views,
  // handles, returns, or opaque ops.
  bool isPrivate(Value base, Operation *escapeScope = nullptr) const {
    Operation *bound = escapeScope ? escapeScope : scope;
    Operation *def = base ? base.getDefiningOp() : nullptr;
    if (!def || !isa<memref::AllocOp, memref::AllocaOp>(def) ||
        !bound->isAncestor(def))
      return false;
    SmallVector<Value> work{base};
    llvm::SmallPtrSet<Value, 16> seen;
    while (!work.empty()) {
      Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      for (Operation *user : value.getUsers()) {
        if (!bound->isAncestor(user))
          return false;
        if (isViewFormingOp(user)) {
          for (Value result : user->getResults())
            if (isa<MemRefType>(result.getType()))
              work.push_back(result);
          continue;
        }
        if (isa<TaskOp, AllDisjointOp, memref::DimOp, memref::RankOp,
                memref::DeallocOp>(user))
          continue;
        if (isa<CallOpInterface>(user) || user->getNumRegions() ||
            user->hasTrait<OpTrait::ReturnLike>())
          return false;
        if (isMemoryEffectFree(user)) {
          // Pure ops with results derived from the buffer may escape storage
          // identity.
          if (user->getNumResults() > 0)
            return false;
          continue;
        }
        auto mem = dyn_cast<MemoryEffectOpInterface>(user);
        if (!mem)
          return false;
        SmallVector<MemoryEffects::EffectInstance> effects;
        mem.getEffects(effects);
        for (const auto &effect : effects) {
          if (isa<MemoryEffects::Write>(effect.getEffect())) {
            // Storing the memref handle itself escapes it.
            if (auto st = dyn_cast<memref::StoreOp>(user)) {
              if (st.getValue() == value)
                return false;
            } else if (auto ast = dyn_cast<affine::AffineStoreOp>(user)) {
              if (ast.getValue() == value)
                return false;
            } else if (effect.getValue() != value &&
                       llvm::is_contained(user->getOperands(), value)) {
              bool isStoredVal = true;
              if (auto cp = dyn_cast<memref::CopyOp>(user))
                isStoredVal = cp.getTarget() != value;
              if (isStoredVal)
                return false;
            }
          }
          if (!isa<MemoryEffects::Read, MemoryEffects::Write,
                   MemoryEffects::Free>(effect.getEffect()))
            return false;
        }
      }
    }
    return true;
  }

  void collect(const ShardOwnership &ownership) {
    DenseMap<Operation *, const TaskOpInfo *> tasks;
    for (const auto &task : graph.tasks)
      tasks[task.op] = &task;
    scope->walk<WalkOrder::PreOrder>([&](Operation *op) {
      auto task = tasks.find(op);
      if (task != tasks.end()) {
        const TaskOpInfo &info = *task->second;
        for (Value value : ownership.observedBy(op))
          add(op, value, &info);
        return WalkResult::skip(); // Task bodies are summarized atomically.
      }
      if (op == scope || isa<dhir::YieldOp, DisjointOp, AllDisjointOp>(op))
        return WalkResult::advance();
      if (isa<CallOpInterface>(op)) {
        add(op, {});
        return WalkResult::skip();
      }
      if (op->hasTrait<OpTrait::ReturnLike>())
        for (Value value : op->getOperands())
          if (isa<MemRefType>(value.getType()))
            add(op, value);
      if (isa<RegionBranchOpInterface>(op)) {
        if (!isa<scf::IfOp, scf::ForOp, scf::WhileOp, scf::ExecuteRegionOp,
                 scf::IndexSwitchOp>(op))
          add(op, {});
        return WalkResult::advance();
      }
      if (auto memory = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memory.getEffects(effects);
        for (auto &effect : effects) {
          if (isa<MemoryEffects::Allocate>(effect.getEffect()))
            continue;
          Value value = effect.getValue();
          if (value && !isa<MemRefType>(value.getType()))
            value = {};
          add(op, value, nullptr, isa<MemoryEffects::Free>(effect.getEffect()));
        }
      } else if (!isMemoryEffectFree(op)) {
        add(op, {});
        return WalkResult::skip();
      }
      return WalkResult::advance();
    });
  }

  Operation *groupEnd(const TaskOpInfo &producer) const {
    Operation *first = producer.op, *last = producer.op;
    llvm::SmallPtrSet<Attribute, 8> placements;
    for (const auto &task : graph.tasks) {
      if (!sameGroup(producer, task))
        continue;
      if (!ordinary(task) || !taskPlacement(task.op) ||
          !placements.insert(taskPlacement(task.op)).second)
        return nullptr;
      if (task.op->isBeforeInBlock(first))
        first = task.op;
      if (last->isBeforeInBlock(task.op))
        last = task.op;
    }
    // Reject groups interleaved with non-member tasks or effectful ops.
    for (Operation *op = first; op != last; op = op->getNextNode()) {
      if (isa<TaskOp>(op)) {
        bool member = llvm::any_of(graph.tasks, [&](const TaskOpInfo &task) {
          return task.op == op && sameGroup(producer, task);
        });
        if (!member)
          return nullptr;
      } else if (!isMemoryEffectFree(op) &&
                 !isa<memref::AllocOp, memref::AllocaOp>(op))
        return nullptr;
    }
    return last;
  }

  // Require matching placements and covering regions across the entire producer
  // group.
  bool matchingWriter(const ShardOwnership &ownership,
                      const TaskOpInfo &producer, unsigned index,
                      const TaskOpInfo &later, unsigned write) const {
    unsigned oldCount = 0, newCount = 0;
    Value base = baseOf(producer.actualBuffer[index]);
    for (const auto &owner : graph.tasks)
      if (sameGroup(producer, owner))
        ++oldCount;
    for (const auto &owner : graph.tasks) {
      if (!sameGroup(later, owner))
        continue;
      ++newCount;
      if (write >= owner.actualBuffer.size() || write >= owner.writes.size() ||
          baseOf(owner.actualBuffer[write]) != base ||
          partitionDim(owner, write) != partitionDim(producer, index) ||
          !plan.outputs.find(owner.op)->second[write].ownership.needsRootGather)
        return false;
    }
    if (oldCount != newCount)
      return false;
    for (const auto &owner : graph.tasks)
      if (sameGroup(producer, owner) &&
          (index >= owner.writes.size() ||
           !ownership.covers(later, write, owner, owner.writes[index])))
        return false;
    return true;
  }

public:
  Builder(const DependencyGraph &graph, Operation *scope, bool print)
      : graph(graph), scope(scope), print(print) {}

  LogicalResult build(const ShardRegions &regions,
                      const ShardAccesses &accesses) {
    ShardOwnership ownership(graph, regions, accesses);
    if (failed(plan.residency.build(scope, graph, regions, accesses, print)))
      return failure();
    for (const auto &task : graph.tasks) {
      auto &list = plan.outputs[task.op];
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        auto &entry = list.emplace_back();
        for (auto *parent = task.op->getParentOp(); parent && parent != scope;
             parent = parent->getParentOp())
          if (graph.guards.contains(parent) &&
              parent->getRegion(0).isAncestor(task.op->getParentRegion()))
            ++entry.guardDepth;
        auto partial =
            task.op->getAttrOfType<DenseI64ArrayAttr>("partialReduce");
        bool reduction = partial && llvm::is_contained(partial.asArrayRef(), i);
        // A private partial has no partition axis. Classify reads of its
        // logical combine destination, which is a whole-buffer result.
        entry.ownership =
            ownership.decide(task, i, reduction ? 0 : partitionDim(task, i));
        Value base = baseOf(i < task.actualBuffer.size() ? task.actualBuffer[i]
                                                         : task.writes[i]);
        if (entry.ownership.kind == OwnershipKind::RetainOwnedShard)
          entry.privateStorage = isPrivate(base);
        entry.refreshReason = task.refresh.lookup(base);
        auto request = task.op->getAttrOfType<BoolAttr>("needBroadcast");
        auto explicitOutputs =
            task.op->getAttrOfType<DenseI64ArrayAttr>("broadcastOutputs");
        if ((request && request.getValue()) ||
            (explicitOutputs &&
             llvm::is_contained(explicitOutputs.asArrayRef(), i)))
          entry.refreshReason = "explicit-broadcast";
        entry.broadcast = task.op->hasAttr("dhir.refreshHint") ||
                          entry.ownership.needsAllRanksBroadcast ||
                          !entry.refreshReason.empty();
        auto *loop = nearestEnclosingSerialLoop(task.op);
        // A saved deferSync hint can outlive the proof that produced it.
        // Without checked input halos, a replicated or cross-owner reader
        // needs this version before the loop exits.
        entry.canDefer = loop && task.op->getParentOp() == loop &&
                         entry.refreshReason.empty() &&
                         (plan.residency.contains(loop) ||
                          (task.op->hasAttr("deferSync") && ordinary(task) &&
                           !entry.ownership.needsAllRanksBroadcast));
        entry.terminalBroadcast =
            !entry.refreshReason.empty() ||
            (entry.broadcast && hasReaderAfterLoop(loop, base));
      }
    }
    collect(ownership);
    if (observations.size() > 4096)
      return success();
    DataFlowSolver solver(DataFlowConfig().setInterprocedural(false));
    SymbolTableCollection symbols;
    solver.load<dataflow::DeadCodeAnalysis>();
    solver.load<dataflow::SparseConstantPropagation>();
    solver.load<BufferDemandAnalysis>(symbols, events, scope);
    if (failed(solver.initializeAndRun(scope)))
      return failure();

    AliasAnalysis aliases(scope);
    aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(scope));
    DominanceInfo dominance(scope);
    for (const auto &task : graph.tasks) {
      if (!ordinary(task))
        continue;
      bool topLevel = outsideLoops(task.op, scope);
      if (!topLevel) {
        // Also allow loop-local private temporaries allocated in the same loop
        // body.
        bool anyLoopLocal = false;
        for (unsigned index = 0;
             index < task.writes.size() && index < task.actualBuffer.size();
             ++index)
          if (Value base = baseOf(task.actualBuffer[index]))
            anyLoopLocal |= isLoopLocalPrivate(task.op, base, scope);
        if (!anyLoopLocal)
          continue;
      }
      Operation *end = groupEnd(task);
      if (!end)
        continue;
      auto *state = solver.lookupState<BufferDemandState>(
          solver.getProgramPointAfter(end));
      if (!state || !state->ready)
        continue;
      for (unsigned index = 0; index < task.writes.size(); ++index) {
        if (index >= task.actualBuffer.size() || partitionDim(task, index) < 0)
          continue;
        Value base = baseOf(task.actualBuffer[index]);
        if (!base || baseOf(task.writes[index]) != base)
          continue;
        bool loopLocal = !topLevel && isLoopLocalPrivate(task.op, base, scope);
        if (!topLevel && !loopLocal)
          continue;
        Operation *escapeScope =
            loopLocal ? base.getDefiningOp()->getParentOp() : nullptr;
        bool privateBuffer = isPrivate(base, escapeScope), ordered = true;
        // Skip if any task observation has an unresolved alias to another
        // buffer.
        for (const auto &use : observations)
          if (use.task && (!use.buffer ||
                           (baseOf(use.buffer) != base &&
                            !disjointStorage(aliases, base, baseOf(use.buffer))
                                 .isProven())))
            ordered = false;
        if (!ordered)
          continue;

        auto localUntil = [&](Operation *anchor) {
          for (unsigned id : state->uses) {
            const auto &use = observations[id];
            // Anchor's gather restores the contract; still check the anchor's
            // own body.
            if (anchor && anchor != use.op &&
                dominance.properlyDominates(anchor, use.op))
              continue;
            if (!use.buffer)
              return false;
            Value other = baseOf(use.buffer);
            if (other != base &&
                disjointStorage(aliases, base, other).isProven())
              continue;
            if (other != base || (use.release && !privateBuffer) ||
                (!use.release &&
                 (!use.task || !ordinary(*use.task) ||
                  !ownership.covers(task, index, *use.task, use.buffer))))
              return false;
          }
          return true;
        };

        Operation *anchor = nullptr;
        // Coalesce observable versions into the latest matching unconditional
        // writer.
        if (!privateBuffer && task.op->getParentOp() == scope) {
          for (const auto &later : graph.tasks) {
            if (!ordinary(later) || later.op->getParentOp() != scope ||
                !end->isBeforeInBlock(later.op))
              continue;
            for (unsigned j = 0;
                 j < later.actualBuffer.size() && j < later.writes.size();
                 ++j) {
              if (baseOf(later.actualBuffer[j]) != base ||
                  !matchingWriter(ownership, task, index, later, j))
                continue;
              auto *candidate = groupEnd(later);
              if (candidate && localUntil(candidate) &&
                  (!anchor || anchor->isBeforeInBlock(candidate)))
                anchor = candidate;
            }
          }
        }
        if (privateBuffer ? !localUntil(nullptr) : !anchor)
          continue;
        auto &entry = plan.outputs[task.op][index];
        if (!entry.refreshReason.empty())
          continue;
        entry.elide = true;
        entry.materializeAt = anchor;
        entry.ownership.kind = OwnershipKind::RetainOwnedShard;
        entry.ownership.needsRootGather = false;
        entry.ownership.needsAllRanksBroadcast = false;
        entry.ownership.reason =
            privateBuffer ? "dataflow: private version used only by its owners"
                          : "dataflow: retain version until a later matching "
                            "writer materializes it";
      }
    }
    return verify();
  }

  LogicalResult verify() const {
    for (const auto &task : graph.tasks)
      for (unsigned i = 0; i < task.writes.size(); ++i) {
        const auto &entry = plan.lookup(task.op, i);
        if (!entry.elide)
          continue;
        if (!entry.materializeAt) {
          Value base = baseOf(task.actualBuffer[i]);
          if (isPrivate(base, isLoopLocalPrivate(task.op, base, scope)
                                  ? base.getDefiningOp()->getParentOp()
                                  : nullptr))
            continue;
          return task.op->emitError(
              "retained output has no materialization obligation");
        }
        // Chains must move forward in the same block and terminate in a gather.
        bool found = false;
        for (const auto &later : graph.tasks) {
          if (later.op != entry.materializeAt ||
              later.op->getBlock() != task.op->getBlock() ||
              !task.op->isBeforeInBlock(later.op))
            continue;
          for (unsigned j = 0;
               j < later.actualBuffer.size() && j < later.writes.size(); ++j)
            if (baseOf(later.actualBuffer[j]) == baseOf(task.actualBuffer[i])) {
              const auto &next = plan.lookup(later.op, j);
              found |= next.elide ? next.materializeAt != nullptr
                                  : next.ownership.needsRootGather;
            }
        }
        if (!found)
          return task.op->emitError(
              "retained output has no later materialization");
      }
    return success();
  }

  OwnershipTransferPlan finish() { return std::move(plan); }
};

FailureOr<OwnershipTransferPlan>
OwnershipTransferPlan::build(const DependencyGraph &graph, Operation *scope,
                             const ShardRegions &regions,
                             const ShardAccesses &accesses, bool print) {
  Builder builder(graph, scope, print);
  if (failed(builder.build(regions, accesses)))
    return failure();
  return builder.finish();
}
} // namespace mlir::dhir
