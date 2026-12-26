#include "analysis/scheduleObservations.h"
#include "analysis/collectiveControl.h"
#include "analysis/accessDependence.h"

#include "analysis/scheduleAlias.h"
#include "analysis/bodyWrites.h"
#include "analysis/shardRegion.h"
#include "includes/clusterConfig.h"
#include "analysis/scheduleControl.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {
namespace {
// A task without a device spec, or whose spec has no GPUs, runs on the CPU.
static TargetType getTargetTypeFromAttr(mlir::Attribute attr) {
  auto spec = mlir::dyn_cast_or_null<mlir::TargetDeviceSpecAttr>(attr);
  return spec && deviceHasGpus(spec) ? TargetType::GPU : TargetType::CPU;
}

static TaskOpInfo makeTaskInfo(dhir::TaskOp task) {
  TaskOpInfo info;
  info.target = getTargetTypeFromAttr(task->getAttr("target"));
  info.op = task.getOperation();
  auto repIdAttr = task->getAttrOfType<mlir::IntegerAttr>("repId");
  info.repId = repIdAttr ? repIdAttr.getInt() : -1;
  for (auto in : task.getInputs())
    info.reads.push_back(in);
  for (auto out : task.getOutputs())
    info.writes.push_back(out);

  info.actualBuffer.append(task.getActualBuffer().begin(),
                           task.getActualBuffer().end());
  info.shardGroup = getSignlessIntValue(task->getAttr("shardGroup"));
  if (auto indices = task->getAttrOfType<DenseI64ArrayAttr>("partialReduce"))
    for (auto index : indices.asArrayRef())
      info.reduceTargets.push_back(info.actualBuffer[index]);
  llvm::SetVector<mlir::Value> captured;
  mlir::getUsedValuesDefinedAbove(task->getRegion(0), captured);
  for (mlir::Value value : captured)
    if (mlir::isa<mlir::BaseMemRefType>(value.getType()) &&
        !llvm::is_contained(info.reads, value) &&
        !llvm::is_contained(info.writes, value))
      info.capturedReads.push_back(value);
  for (mlir::Value value : collectBodyWrites(task->getRegion(0)))
    if (!llvm::is_contained(info.writes, value))
      info.capturedWrites.push_back(value);
  return info;
}

// Use the same storage proof at selection and on the saved schedule. Only
// contained views can inherit disjointness of their source descriptors.
SmallVector<Value> readBases(Value view) {
  SmallVector<Value> bases;
  if (!view || !isa<BaseMemRefType>(view.getType()) ||
      !collectUnderlyingMemRefs(view, bases, nullptr, nullptr,
                                ViewTraversal::Contained))
    return {};
  return bases;
}
} // namespace

bool hasUnresolvedRead(Operation *op) {
  auto effects = getEffectsRecursively(op);
  return !effects || llvm::any_of(*effects, [](const auto &effect) {
    return isa<MemoryEffects::Read>(effect.getEffect()) &&
           readBases(effect.getValue()).empty();
  });
}

void ScheduleObservations::add(Operation *op, Value view,
                               BufferObservation::Kind kind) {
  if (view && !isa<BaseMemRefType>(view.getType()))
    view = {};
  auto record = [&](Value observed, Value base) {
    unsigned id = observations.size();
    observations.push_back({kind, op, observed, base});
    if (!base)
      unknown.push_back(id);
    else if (isFreshAllocation(base))
      byBase[base].push_back(id);
    else
      external.push_back(id);
  };
  if (kind != BufferObservation::Read && kind != BufferObservation::Task)
    return record(view, uniqueBufferBase(view));
  // A select or branch can observe any alternative. A failed trace must
  // still reach every possibly overlapping output through the unknown bucket.
  auto bases = readBases(view);
  if (bases.empty())
    return record(view, {});
  for (Value base : bases)
    record(bases.size() == 1 ? view : base, base);
}

void ScheduleObservations::collectTask(TaskOp task, unsigned stage) {
  stages[task] = stage;
  auto &info = tasks.try_emplace(task, makeTaskInfo(task)).first->second;
  llvm::SetVector<Value> views;
  for (Value value :
       llvm::concat<Value>(info.reads, info.capturedReads, info.reduceTargets))
    if (isa<BaseMemRefType>(value.getType()))
      views.insert(value);
  // An unnamed read or a global fetched inside the task need not appear in
  // the captures. Keep the task atomic even when its body contains regions.
  bool opaque = false;
  task.getBody().walk([&](Operation *op) {
    auto memory = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memory) {
      opaque |= !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>();
      return;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    memory.getEffects(effects);
    for (auto &effect : effects) {
      if (!isa<MemoryEffects::Read>(effect.getEffect()))
        continue;
      Value value = effect.getValue();
      if (!value || !isa<BaseMemRefType>(value.getType())) {
        opaque = true;
        continue;
      }
      value = resolveTaskOperand(task, value);
      auto bases = readBases(value);
      if (bases.empty())
        opaque = true;
      else if (llvm::any_of(bases, [&](Value base) {
                 return !isFreshAllocation(base) ||
                        !task->isAncestor(base.getDefiningOp());
               }))
        views.insert(value);
    }
  });
  if (opaque) {
    info.touchesUnknownMemory = true;
    add(task, {}, BufferObservation::Task);
  }
  info.memoryReads.append(views.begin(), views.end());
  // Until a complete overwrite is proved, the outgoing slab also observes
  // every untouched cell. It is already a write for dependency purposes.
  views.insert(info.writes.begin(), info.writes.end());
  for (Value view : views)
    add(task, view, BufferObservation::Task);
}

ScheduleObservations::ScheduleObservations(ScheduleOp schedule,
                                           ArrayRef<ScheduleStage> parts,
                                           const ScalarDeliveryPlan &scalars)
    : scope(schedule), aliases(schedule) {
  aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(schedule));
  // Stage roots partition the selected arm. The ordered entry fallback is
  // mutually exclusive with every producer in this inventory.
  for (auto [index, part] : llvm::enumerate(parts)) {
    auto visit = [&](Operation *op) {
      if (auto task = dyn_cast<TaskOp>(op)) {
        collectTask(task, index);
        return WalkResult::skip();
      }
      if (isa<dhir::YieldOp, AllDisjointOp>(op))
        return WalkResult::advance();
      if (scalars.rootLoads.contains(op)) {
        // Still a real demand at the snapshot point, including for the
        // backward elision analysis. Peers only receive the loaded scalar.
        add(op, getAccessOperands(op)->buffer, BufferObservation::RootRead);
        return WalkResult::skip();
      }
      if (op->hasTrait<OpTrait::ReturnLike>())
        for (Value v : op->getOperands())
          if (isa<BaseMemRefType>(v.getType()))
            add(op, v, BufferObservation::Escape);
      auto memory = dyn_cast<MemoryEffectOpInterface>(op);
      if (isa<CallOpInterface>(op) ||
          (!memory && !op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())) {
        add(op, {}, BufferObservation::Opaque);
      } else if (memory) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memory.getEffects(effects);
        for (auto &effect : effects) {
          auto *kind = effect.getEffect();
          if (isa<MemoryEffects::Allocate>(kind))
            continue;
          add(op, effect.getValue(),
              isa<MemoryEffects::Read>(kind)    ? BufferObservation::Read
              : isa<MemoryEffects::Write>(kind) ? BufferObservation::Write
              : isa<MemoryEffects::Free>(kind)  ? BufferObservation::Release
                                                : BufferObservation::Opaque);
        }
      }
      return WalkResult::advance();
    };
    if (auto loop = part.taskLoop)
      loop->walk<WalkOrder::PreOrder>(visit);
    for (auto *op : part.ops)
      op->walk<WalkOrder::PreOrder>(visit);
  }
}

void ScheduleObservations::forPotentialUses(
    Value base, function_ref<void(const BufferObservation &)> inspect) const {
  if (!base) {
    for (const auto &use : observations)
      inspect(use);
  } else {
    auto visit = [&](ArrayRef<unsigned> ids) {
      for (unsigned id : ids)
        inspect(observations[id]);
    };
    visit(unknown);
    if (isFreshAllocation(base)) {
      auto found = byBase.find(base);
      if (found != byBase.end())
        visit(found->second);
    } else
      visit(external);
  }
}

OutputDemand ScheduleObservations::demand(Operation *producer, Value output,
                                          const DependencyGraph &graph) {
  OutputDemand result;
  // Only a delivery to a different node can overwrite storage with a
  // different alias topology. Local conflicts still constrain motion.
  auto devices = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  bool hasPeers = !devices || devices.size() != 1;
  auto bases = readBases(output);
  if (bases.empty())
    bases.push_back({});
  Value base;
  Operation *loop = nearestEnclosingSerialLoop(producer);
  unsigned stage = stages.find(producer)->second;
  auto inspect = [&](const BufferObservation &use) {
    bool task = use.kind == BufferObservation::Task;
    if (task && stages.lookup(use.op) < stage)
      return;
    if (precedesVersion(producer, use.op) ||
        inMutuallyExclusiveRankAgreedBranch(producer, use.op, scope,
                                            graph.guards))
      return;
    if (disjointStorage(aliases, base, use.base).isProven() ||
        (base && use.base &&
         ((isa<BlockArgument>(use.base) && isUnescapedGlobal(base)) ||
          (isa<BlockArgument>(base) && isUnescapedGlobal(use.base)))) ||
        (base && use.base && base != use.base &&
         graph.guards.provesDisjoint(producer, output, use.view)))
      return;
    bool inside = loop && loop->isAncestor(use.op);
    if (!task && inside)
      result.serialConflictInLoop = true;
    // A release or serial store prevents motion, but demands no old bytes.
    if (use.kind == BufferObservation::Release ||
        use.kind == BufferObservation::Write)
      return;
    if (use.kind == BufferObservation::RootRead) {
      result.rootReader = true;
      return;
    }
    if (hasPeers && use.kind != BufferObservation::Escape &&
        (!base || base != use.base))
      result.unresolvedAlias = true;
    // A root-only scalar use says nothing about independent task reads of
    // the buffer. Recheck placement on the actual direct task operands,
    // including old cells observed by a partial writer on another node.
    if (task && base && base == use.base && stages.lookup(use.op) == stage &&
        !producer->hasAttr("outputPartitionDims") &&
        cast<TaskOp>(producer).getTarget() !=
            cast<TaskOp>(use.op).getTarget() &&
        !disjointSubviews(output, use.view, inside ? loop : nullptr)) {
      auto target = cast<TaskOp>(use.op).getTarget();
      auto delivery = devices && !devices.empty() && devices[0] == target
                          ? OutputDelivery::NodeZero
                          : OutputDelivery::EveryNode;
      result.directReader = std::max(result.directReader, delivery);
    }
    result.laterStage |= task && stages.lookup(use.op) > stage;
    if (!task && use.kind != BufferObservation::Escape && !result.serialReader)
      result.serialReader = use.op;
    result.afterLoop |= loop && !inside;
  };
  for (Value alternative : bases) {
    base = alternative;
    forPotentialUses(base, inspect);
  }
  return result;
}

bool ScheduleObservations::loopInvariant(Value base, Operation *loop,
                                         const ScheduleGuards &guards) {
  auto conflicts = [&](Value other) {
    return !other || !guards.provesSeparated(aliases, loop, base, other);
  };
  for (const auto &use : observations) {
    if (!loop->isAncestor(use.op))
      continue;
    if (use.kind == BufferObservation::Task) {
      const auto &info = tasks.find(use.op)->second;
      if (info.touchesUnknownMemory || llvm::any_of(info.writes, conflicts) ||
          llvm::any_of(info.actualBuffer, conflicts) ||
          llvm::any_of(info.capturedWrites, conflicts) ||
          llvm::any_of(info.reduceTargets, conflicts))
        return false;
    } else if (use.kind == BufferObservation::Opaque ||
               ((use.kind == BufferObservation::Write ||
                 use.kind == BufferObservation::Release) &&
                conflicts(use.view)))
      return false;
  }
  return true;
}

FailureOr<SmallVector<Value>>
ScheduleObservations::entryInputs(const TaskOpInfo &info,
                                  const ScheduleGuards &guards) {
  auto task = cast<TaskOp>(info.op);
  auto devices = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  if (task.getTarget() == devices[0])
    return SmallVector<Value>();
  llvm::MapVector<Value, SmallVector<Value>> inputs;
  bool untraced = false;
  auto observe = [&](Value view) {
    auto bases = readBases(view);
    if (bases.empty()) {
      // A reinterpretation can reach outside the packed source. Never
      // silently execute a peer read on its unsynchronized local descriptor.
      if (!collectUnderlyingMemRefs(view, bases) ||
          llvm::any_of(bases, [&](Value v) { return isa<BlockArgument>(v); }))
        untraced = true;
      return;
    }
    for (Value base : bases)
      if (auto arg = dyn_cast<BlockArgument>(base);
          arg && arg.getOwner() == &scope.getBody().front())
        inputs[arg].push_back(view);
  };
  DenseSet<Value> covered;
  // An output operand or a captured descriptor need not read any bytes.
  // Use the effects of the actual body, including implicit captures.
  task.getBody().walk([&](MemoryEffectOpInterface op) {
    if (auto store = dyn_cast<memref::StoreOp>(op.getOperation())) {
      Operation *domain = fullStoreDomain(store);
      if (domain && domain->getParentOp() == task)
        covered.insert(resolveTaskOperand(task, store.getMemRef()));
    } else if (auto copy = dyn_cast<memref::CopyOp>(op.getOperation());
               copy && copy->getParentOp() == task)
      covered.insert(resolveTaskOperand(task, copy.getTarget()));
    // A dominating store to the same coordinates supplies a later load
    // even inside a nested reduction. It needs no entry value.
    if (auto load = dyn_cast<memref::LoadOp>(op.getOperation())) {
      for (Operation *at = load; at != task; at = at->getParentOp())
        for (Operation *p = at->getPrevNode(); p; p = p->getPrevNode())
          if (auto store = dyn_cast<memref::StoreOp>(p);
              store && store.getMemRef() == load.getMemRef() &&
              llvm::equal(store.getIndices(), load.getIndices()))
            return;
    }
    SmallVector<MemoryEffects::EffectInstance> effects;
    op.getEffects(effects);
    for (auto &effect : effects) {
      if (!isa<MemoryEffects::Read>(effect.getEffect()) || !effect.getValue())
        continue;
      observe(resolveTaskOperand(task, effect.getValue()));
    }
  });
  // Transport observes the old bytes of any hole, including an untaken
  // store with no explicit load. A declared output alone is not a kill.
  for (auto [i, output] : llvm::enumerate(info.writes)) {
    if (covered.contains(output))
      continue;
    if (task.getOutputPartitionDimsAttr() &&
        cast<MemRefType>(output.getType()).getRank() == 1) {
      auto region = getShardRegion(task, i);
      if (failed(region))
        return failure();
      if (region->axis == 0 &&
          task.getBody()
              .walk([&](memref::StoreOp store) {
                auto *band = store->getParentOp();
                if (band->getParentOp() != task ||
                    resolveTaskOperand(task, store.getMemRef()) != output ||
                    (!isa<scf::ForOp>(band) &&
                     !(isa<scf::ParallelOp>(band) &&
                       cast<scf::ParallelOp>(band).getNumLoops() == 1)))
                  return WalkResult::advance();
                auto delta = getShardDisplacement(store, *region, output);
                return succeeded(delta) && *delta == 0 ? WalkResult::interrupt()
                                                       : WalkResult::advance();
              })
              .wasInterrupted())
        continue;
    }
    observe(output);
  }
  if (untraced)
    return task.emitOpError(
        "cannot trace peer access to contained entry storage");
  // Direct output delivery already accounts for every later observer
  // (including same-owner reads). Only a complete preceding assignment
  // can replace the entry value. Never infer coverage from an ID.
  auto supplied = [&](Value base, ArrayRef<Value> reads) {
    DenseMap<Value, int64_t> prefix;
    SmallVector<Value> written;
    for (Operation *p = task->getPrevNode(); p; p = p->getPrevNode()) {
      auto producer = dyn_cast<TaskOp>(p);
      if (!producer) {
        if (!isMemoryEffectFree(p) &&
            !isa<memref::LoadOp, affine::AffineLoadOp>(p))
          break;
        continue;
      }
      for (Value out : producer.getOutputs()) {
        if (uniqueBufferBase(out) != base) {
          if (!guards.provesSeparated(aliases, task, out, base))
            return false;
          continue;
        }
        auto part = producer->getAttrOfType<BoolAttr>("partitioned");
        if (!producer.getOutputPartitionDimsAttr() && out == base && part &&
            !part.getValue())
          return true;
        if (out.getDefiningOp<memref::SubViewOp>() &&
            (!producer.getOutputPartitionDimsAttr() ||
             producer.getTarget() == task.getTarget()))
          written.push_back(out);
      }
    }
    if (written.empty())
      return false;
    if (llvm::all_of(reads, [&](Value view) {
          return llvm::any_of(written, [&](Value out) {
            return isSameOrSafeViewOf(view, out) ||
                   shardRegionContains(out, view).isProven();
          });
        }))
      return true;
    // A complete set of adjacent slabs can also supply a whole read.
    for (Value out : llvm::reverse(written)) {
      auto slab = getSlabRegion(out, 0);
      if (!slab)
        continue;
      auto count = getConstantIntValue(slab->extent);
      auto &end = prefix[slab->base];
      if (!count || *count < 0 || getConstantIntValue(slab->offset) != end ||
          llvm::AddOverflow(end, *count, end))
        continue;
      if (end == cast<MemRefType>(slab->base.getType()).getDimSize(0) &&
          llvm::all_of(reads, [&](Value view) {
            return isSameOrSafeViewOf(view, slab->base);
          }))
        return true;
    }
    return false;
  };
  auto replicated = [&](Value base, ArrayRef<Value> reads) {
    unsigned i = cast<BlockArgument>(base).getArgNumber();
    auto input = cast<DictionaryAttr>(scope.getInputs()[i]);
    auto attrs = dyn_cast_or_null<DictionaryAttr>(input.get("attrs"));
    if (!attrs || !isa_and_nonnull<UnitAttr>(attrs.get("dhir.replicated")))
      return false;
    auto conflicts = [&](Value other) {
      return !other || (!guards.provesSeparated(aliases, task, base, other) &&
                        !llvm::all_of(reads, [&](Value view) {
                          return disjointStaticSubviews(
                              view, other, nearestEnclosingSerialLoop(task));
                        }));
    };
    for (const auto &use : observations) {
      if (precedesVersion(use.op, task) ||
          inMutuallyExclusiveRankAgreedBranch(task, use.op, scope, guards))
        continue;
      if (use.kind == BufferObservation::Task) {
        if (use.op == task && !nearestEnclosingSerialLoop(task))
          continue;
        const auto &writer = tasks.find(use.op)->second;
        if (llvm::any_of(writer.writes, conflicts) ||
            llvm::any_of(writer.capturedWrites, conflicts))
          return false;
      } else if (use.kind == BufferObservation::Opaque ||
                 ((use.kind == BufferObservation::Write ||
                   use.kind == BufferObservation::Release) &&
                  conflicts(use.view)))
        return false;
    }
    return true;
  };
  SmallVector<Value> result;
  for (const auto &item : inputs)
    if (!replicated(item.first, item.second) &&
        !supplied(item.first, item.second))
      result.push_back(item.first);
  return result;
}

LogicalResult ScheduleObservations::planDirect(const DependencyGraph &graph,
                                               DirectTransfers &plan) {
  for (const TaskOpInfo &info : graph.tasks) {
    if (info.isMemoryOp)
      continue;
    auto task = cast<TaskOp>(info.op);
    auto &outputs = plan[task];
    for (auto [i, output] : llvm::enumerate(info.writes)) {
      auto need = demand(task, output, graph);
      auto delivery = requestedDelivery(task, i);
      if (delivery == OutputDelivery::Local &&
          (need.rootReader || need.directReader == OutputDelivery::NodeZero))
        delivery = OutputDelivery::NodeZero;
      if (delivery != OutputDelivery::EveryNode &&
          (need.serialReader || need.laterStage ||
           need.directReader == OutputDelivery::EveryNode ||
           (need.rootReader && need.unresolvedAlias))) {
        // A new delivery to a peer can overwrite *another* live input there.
        // Alias topology can differ across ranks. A may-alias observation
        // alone cannot authorize adding a broadcast to an explicit schedule.
        if (need.unresolvedAlias)
          return task.emitOpError()
                 << "cannot establish safe delivery of output " << i
                 << " across possibly aliased descriptors";
        delivery = OutputDelivery::EveryNode;
      }
      outputs.push_back(delivery);
    }
  }
  return success();
}
} // namespace mlir::dhir
