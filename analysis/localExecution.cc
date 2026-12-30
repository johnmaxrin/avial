#include "analysis/localExecution.h"

#include "analysis/integerScatterAnalysis.h"
#include "analysis/kernelDescription.h"
#include "analysis/bodyWrites.h"
#include "analysis/depGraph.h"
#include "analysis/opCost.h"
#include "analysis/scheduleAlias.h"
#include "analysis/scheduleControl.h"
#include "includes/clusterConfig.h"
#include "includes/dhirOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"

namespace mlir::dhir {
namespace {
bool usesDevice(TaskOp task) {
  return deviceHasGpus(cast<TargetDeviceSpecAttr>(task.getTarget()));
}

bool canPrivatize(scf::ForOp loop, const IntegerScatterPlan &plan,
                  ScheduleOp schedule) {
  if (!plan.proof.isProven() ||
      DataLayout::closest(loop).getTypeSizeInBits(
          loop.getInductionVar().getType()) != 64 ||
      !llvm::all_of(plan.ordinaryWrites, [](Value v) {
        return cast<MemRefType>(v.getType()).getLayout().isIdentity();
      }))
    return false;
  for (const auto &target : plan.reductions) {
    auto t = cast<MemRefType>(target.buffer.getType());
    if (!t.getLayout().isIdentity() ||
        !t.getElementType().isSignlessInteger() ||
        !supportsRuntimeDisjointLayout(target.buffer))
      return false;
  }
  // A resumable checkpoint may only rely on facts independently rechecked
  // from its current control, never on a pointer comparison on one rank.
  AliasAnalysis aliases(schedule);
  aliases.addAnalysisImplementation(ScheduleAllocationAliasAnalysis(schedule));
  ScheduleGuards guards;
  guards.indexAncestors(loop);
  return llvm::all_of(plan.runtimeDisjoint, [&](auto pair) {
    return guards.provesSeparated(aliases, loop, pair.first, pair.second);
  });
}
} // namespace

FailureOr<AxisPayloadPlan> planAxisPayload(ReplicateOp op, Value iv,
                                           bool hasDeviceOwner) {
  AxisPayloadPlan plan;
  Operation *loop = iv.getParentRegion()->getParentOp();
  ArrayPartitioningAnalysis access(loop, iv);
  auto stencil = op->getAttrOfType<StringAttr>("pattern");
  auto collectHalo = [&](const ArrayPartitioningInfo &info) {
    if (!stencil || stencil.getValue() != "stencil" ||
        (!info.haloLeft && !info.haloRight))
      return;
    if (plan.stencilAxis == -1)
      plan.stencilAxis = info.partitionDimension;
    else if (plan.stencilAxis != info.partitionDimension)
      plan.stencilAxis = -2;
    plan.left = std::max(plan.left, info.haloLeft);
    plan.right = std::max(plan.right, info.haloRight);
  };
  for (Value input : op.getReads()) {
    auto info = access.analyzeArray(input);
    collectHalo(info);
    // A conditional read need not establish the whole interval.
    if (info.strategy != info.NO_PARTITION &&
        (info.haloLeft || info.haloRight ||
         !coversPartitionInterval(iv, input, info.partitionDimension)))
      info.strategy = info.NO_PARTITION;
    plan.inputs.push_back(info);
  }
  llvm::SmallPtrSet<Value, 4> targets;
  for (auto [i, out] : llvm::enumerate(op.getWrites())) {
    auto type = dyn_cast<MemRefType>(out.getType());
    if (!supportsPartitionTransfer(type))
      return op.emitError(
          "output cannot be represented as a supported partition view");
    auto info = access.analyzeArray(out);
    if (!info.writes.seen)
      return op.emitError("replicate output is never stored to");
    collectHalo(info);
    if (info.writes.axis) {
      info.partitionDimension = *info.writes.axis;
      if (!coversPartitionInterval(iv, out, info.partitionDimension))
        return op.emitError()
               << "cannot prove complete transfer interval for output " << i;
      // An offset read cannot be truncated to the store's own slice.
      if (info.haloLeft || info.haloRight)
        info.strategy = info.NO_PARTITION;
    } else {
      if (!type.getLayout().isIdentity())
        return op.emitError("partialReduce output requires an identity layout");
      if (!targets.insert(out).second)
        return op.emitError("duplicate reduction destination");
    }
    plan.outputs.push_back(info);
  }
  if (plan.stencilAxis == -2)
    return op.emitError(
        "stencil operands require halos on inconsistent dimensions");
  plan.reductions.resize(plan.outputs.size());
  plan.hasReduction = !targets.empty();
  if (plan.hasReduction) {
    auto serial = dyn_cast<scf::ForOp>(loop);
    if (!serial || hasDeviceOwner || plan.stencilAxis >= 0)
      return op.emitError(
          "integer scatter requires a CPU loop without stencil metadata");
    auto proof = analyzeIntegerScatter(serial, targets);
    if (!proof.proof.isProven() || proof.reductions.size() != targets.size())
      return op.emitError("unverified integer scatter: ") << proof.proof.reason;
    for (auto &target : proof.reductions) {
      auto slot = llvm::find(op.getWrites(), target.buffer);
      plan.reductions[slot - op.getWrites().begin()] = target.kind;
    }
  } else {
    plan.translations = collectShardIndexUses(iv);
  }
  if (!plan.translations) {
    for (auto &info :
         llvm::concat<ArrayPartitioningInfo>(plan.inputs, plan.outputs)) {
      info.strategy = info.NO_PARTITION;
      info.partitionReason = "loop requires global indices";
    }
  }
  return plan;
}

LocalExecution planLocalExecution(Operation *payload, TaskOp task,
                                  int64_t minimumWork, bool enabled) {
  LocalBand band{0, {}, usesDevice(task)};
  bool preserveRank = false;
  if (auto loop = dyn_cast<scf::ParallelOp>(payload)) {
    band.work = getLoopWork(loop);
    band.reduction = loop.getNumReductions() != 0;
    band.parallelTrips = getParallelTrips(loop);
    // Without a bounded work estimate we cannot shorten an existing band.
    // A mapping or other annotation may also depend on the original rank.
    preserveRank = band.work == kLargeWork ||
                   !loop->getDiscardableAttrDictionary().empty();
  } else {
    auto kernel = describeKernel(payload);
    auto axes = ArrayRef(kernel.domain);
    while (!axes.empty() && axes.front().order != KernelAxis::Parallel)
      axes = axes.drop_front();
    // Every iteration of an outer ordered loop starts a separate team.
    band.work = getBodyCost(cast<linalg::LinalgOp>(payload));
    for (auto &axis : axes)
      band.work = getWork(axis.trips, band.work);
    for (auto &axis : axes.take_while([](const KernelAxis &axis) {
           return axis.order == KernelAxis::Parallel;
         }))
      band.parallelTrips.push_back(axis.trips);
    if (!band.device && !kernel.purePayload) {
      // Inner temporaries are private to one invocation. A capture outside
      // the iteration must be read-only and separated from every destination.
      if (kernel.sideWrites || kernel.unknownEffects)
        return {LocalExecution::Serial, 0};
      auto scope = task->getParentOfType<ScheduleOp>();
      AliasAnalysis aliases(scope ? scope.getOperation() : task.getOperation());
      ScheduleGuards guards;
      guards.indexAncestors(payload);
      for (const auto &access :
           ArrayRef(kernel.accesses).drop_front(kernel.operandCount)) {
        Value base = uniqueBufferBase(access.value);
        if (isFreshAllocation(base) &&
            payload->isAncestor(base.getDefiningOp()) &&
            isPrivateAllocation(base, payload))
          continue;
        if (access.writes || llvm::any_of(kernel.outputs, [&](Value dst) {
              return !guards.provesSeparated(aliases, payload, access.value,
                                             dst);
            }))
          return {LocalExecution::Serial, 0};
      }
    }
  }
  auto plan = chooseLocalExecution(band, minimumWork, enabled);
  if (preserveRank && plan.kind == LocalExecution::Workshare)
    plan.dimensions = band.parallelTrips.size();
  return plan;
}

SmallVector<PrivateUpdatePlan, 2> planPrivateUpdates(TaskOp task,
                                                     int64_t minimumWork) {
  SmallVector<PrivateUpdatePlan, 2> result;
  auto slots = task->getAttrOfType<DenseI64ArrayAttr>("partialReduce");
  auto schedule = task->getParentOfType<ScheduleOp>();
  if (!slots || !schedule || usesDevice(task))
    return result;
  llvm::SmallPtrSet<Value, 4> partials;
  for (auto slot : slots.asArrayRef())
    partials.insert(task.getOutputs()[slot]);
  // Stop at a selected band, including its ordered fold. Only nested serial
  // loops are candidates, so no nested teams or task initialization is moved.
  std::function<void(Block &)> inspect = [&](Block &body) {
    for (auto loop : body.getOps<scf::ForOp>()) {
      auto proof = analyzeIntegerScatter(loop, partials);
      if (canPrivatize(loop, proof, schedule)) {
        LocalBand band{getLoopWork(loop), {ShapedType::kDynamic}, false};
        if (chooseLocalExecution(band, minimumWork, true).kind ==
            LocalExecution::Workshare) {
          // Bound the combined footprint of all private accumulators per
          // invocation. The builder checks runtime extents before allocation.
          result.push_back(
              {loop, std::move(proof.reductions), 256, 64 * 1024 * 1024});
          continue;
        }
      }
      inspect(*loop.getBody());
    }
  };
  inspect(task.getBody().front());
  return result;
}

bool canRetileOnHost(scf::ParallelOp loop) {
  bool host = false;
  for (Operation *p = loop; p; p = p->getParentOp()) {
    if (isa<gpu::GPUModuleOp, gpu::LaunchOp, gpu::GPUFuncOp>(p) ||
        p->hasAttr("dhir.local_workshare_general_guard") ||
        p->hasAttr("dhir.local_workshare_general") ||
        p->hasAttr("dhir.local_histogram_guard") ||
        (p != loop && isa<scf::ParallelOp>(p)))
      return false;
    if (auto task = dyn_cast<TaskOp>(p)) {
      if (usesDevice(task))
        return false;
      host = true;
    }
    host |= p->hasAttr("dhir.local_cpu_region");
  }
  return host;
}
} // namespace mlir::dhir
