#include "analysis/scheduleObservations.h"
#include "analysis/collectiveControl.h"
#include "analysis/accessDependence.h"

#include "analysis/scheduleAlias.h"
#include "analysis/bodyWrites.h"
#include "analysis/shardRegion.h"
#include "includes/clusterConfig.h"
#include "analysis/scheduleControl.h"
#include "mlir/Interfaces/CallInterfaces.h"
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

// A fresh local allocation cannot be another allocation or an entry buffer.
// Unknown provenance must still be checked against every such allocation.
bool isFresh(Value base) {
  return base && isa_and_nonnull<memref::AllocOp, memref::AllocaOp>(
                     base.getDefiningOp());
}
} // namespace

void ScheduleObservations::add(Operation *op, Value view,
                               BufferObservation::Kind kind) {
  if (view && !isa<BaseMemRefType>(view.getType()))
    view = {};
  Value base = uniqueBufferBase(view);
  unsigned id = observations.size();
  observations.push_back({kind, op, view, base});
  if (!base)
    unknown.push_back(id);
  else if (isFresh(base))
    byBase[base].push_back(id);
  else
    external.push_back(id);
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
      Value base = uniqueBufferBase(value);
      if (!base)
        opaque = true;
      else if (!isFresh(base) || !task->isAncestor(base.getDefiningOp()))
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

OutputDemand ScheduleObservations::demand(Operation *producer, Value output,
                                          const DependencyGraph &graph) {
  OutputDemand result;
  // Only a delivery to a different node can overwrite storage with a
  // different alias topology. Local conflicts still constrain motion.
  auto devices = scope->getParentOfType<ModuleOp>()->getAttrOfType<ArrayAttr>(
      kTargetDevicesAttrName);
  bool hasPeers = !devices || devices.size() != 1;
  Value base = uniqueBufferBase(output);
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
        !disjointStaticSubviews(output, use.view, inside ? loop : nullptr)) {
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
  if (!base) {
    for (const auto &use : observations)
      inspect(use);
  } else {
    auto visit = [&](ArrayRef<unsigned> ids) {
      for (unsigned id : ids)
        inspect(observations[id]);
    };
    visit(unknown);
    if (isFresh(base)) {
      auto found = byBase.find(base);
      if (found != byBase.end())
        visit(found->second);
    } else
      visit(external);
  }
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
