#include "conversions/shardSchedule.h"
#include "analysis/ownershipPlan.h"
#include "conversions/runtimeMemoryGuards.h"
#include "conversions/reductionLowering.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/SmallSet.h"
#include <map>
#include <set>
using namespace mlir;
using namespace mlir::dhir;
static mlir::Value
materializeOpFoldResult(OpFoldResult ofr, ConversionPatternRewriter &rewriter) {
  if (auto val = dyn_cast<mlir::Value>(ofr))
    return val;
  if (auto attr = mlir::dyn_cast<mlir::Attribute>(ofr)) {
    mlir::IntegerAttr intAttr =
        mlir::dyn_cast<mlir::IntegerAttr>(ofr.get<Attribute>());
    return rewriter.create<arith::ConstantIndexOp>(
        rewriter.getUnknownLoc(), intAttr.getValue().getSExtValue());
  }

  llvm_unreachable("Unsupported OpFoldResult kind");
}
// Allocate a buffer with the same type and runtime extents as `like`.  Used as
// the receive side of a reduction combine, so it must match element for element
// or the transfer count would disagree with the sender's.
static Value createMirrorBuffer(OpBuilder &builder, Location loc, Value like) {
  auto type = cast<MemRefType>(like.getType());
  if (!type.getLayout().isIdentity())
    return Value();
  SmallVector<Value> dynSizes;
  for (unsigned dim = 0; dim < (unsigned)type.getRank(); ++dim)
    if (type.isDynamicDim(dim))
      dynSizes.push_back(
          builder.create<memref::DimOp>(loc, like, (int64_t)dim));
  return builder.create<memref::AllocOp>(loc, type, dynSizes);
}

// dst[i] += src[i] over the whole extent of both.
//
// The addition is modular across all bitwidths to preserve `arith.addi`
// semantics: signless i8/i16 does not imply unsigned saturation, and unflagged
// integer additions wrap on overflow. Inferring saturating behavior solely from
// narrow bitwidths miscompiled valid arithmetic — e.g., four i8 additions of
// 100 evaluate to 144 (modular wrap), not a saturated 255.
//
// Saturating accumulation belongs to a different reduction algebra. Supporting
// it requires explicit proof from the source operation (such as a clamped RMW
// attribute), rather than an assumption based on type width.
static void emitElementwiseAccumulate(
    OpBuilder &builder, Location loc, Value dst, Value src,
    std::optional<mlir::dhir::IntegerReductionKind> kind) {
  if (kind) {
    mlir::dhir::combineReductionBuffers(builder, loc, dst, src, *kind);
    return;
  }
  auto dstType = cast<MemRefType>(dst.getType());
  Type elemType = dstType.getElementType();

  SmallVector<Value> indices;
  std::function<void(unsigned)> emitDim = [&](unsigned dim) {
    if (dim == (unsigned)dstType.getRank()) {
      Value current = builder.create<memref::LoadOp>(loc, dst, indices);
      Value incoming = builder.create<memref::LoadOp>(loc, src, indices);
      Value sum;
      if (isa<FloatType>(elemType))
        sum = builder.create<arith::AddFOp>(loc, current, incoming);
      else
        sum = builder.create<arith::AddIOp>(loc, current, incoming);
      builder.create<memref::StoreOp>(loc, sum, dst, indices);
      return;
    }

    Value lower = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value upper;
    if (dstType.isDynamicDim(dim))
      upper = builder.create<memref::DimOp>(loc, dst, (int64_t)dim);
    else
      upper =
          builder.create<arith::ConstantIndexOp>(loc, dstType.getDimSize(dim));
    Value step = builder.create<arith::ConstantIndexOp>(loc, 1);
    auto forOp = builder.create<scf::ForOp>(loc, lower, upper, step);
    builder.setInsertionPointToStart(forOp.getBody());
    indices.push_back(forOp.getInductionVar());
    emitDim(dim + 1);
    indices.pop_back();
    builder.setInsertionPointAfter(forOp);
  };
  emitDim(0);
}

// One buffer's assembled shards, indexed by node.  Populated by emitLevelSync
// when a gather-then-broadcast is being fused into a single MPI_Allgatherv:
// startByNode[i]/sizeByNode[i] are node i's shard's dim-0 offset and row count
// in the base allocation's coordinates.  A slot is Value() until the task that
// writes that node's shard fills it; `present[i]` records that it was.
struct AllgathervEntry {
  llvm::SmallVector<mlir::Value> startByNode;
  llvm::SmallVector<mlir::Value> sizeByNode;
  llvm::SmallVector<bool> present;
  // Node 0 owns the first shard, so its partition-dim start is the loop's
  // lower bound.  When that folds to a constant 0 the partition begins at the
  // buffer origin; together with the replicate lowering's contiguous tiling
  // this is what makes the assembled shards cover the whole leading
  // dimension.  A non-zero origin (gaussian gathers [pivot+1, N)) means the
  // untiled prefix would keep each rank's own data under an all-gather while
  // the old broadcast shipped the root's -- a silent divergence, so such a
  // buffer is not eligible and falls back to gather + broadcast.
  bool originZero = false;
  bool sawNode0 = false;
};

LogicalResult mlir::dhir::emitShardSchedule(ScheduleOp op, Block &body,
                                            ConversionPatternRewriter &rewriter,
                                            IRMapping &mapping,
                                            const ClusterValues &cluster,
                                            Value rankNode,
                                            bool printOwnership) {
  auto loc = op.getLoc();
  auto retVal = mpi::RetvalType::get(rewriter.getContext());
  Value nodeToRankMap = cluster.nodeToRank;
  int numNodes = cluster.numNodes;
  DenseMap<Attribute, int> deviceToIndex;
  for (auto [i, d] : llvm::enumerate(
           cluster.module->getAttrOfType<ArrayAttr>("dhir.target_devices")))
    deviceToIndex[d] = i;
  DependencyGraph dependencyGraph;
  if (failed(dependencyGraph.planShards(op, body)))
    return failure();
  dependencyGraph.printDiGraph();
  // Validate reduction descriptors once before mutation; reject malformed or
  // inconsistent kinds.
  using ReductionKinds =
      SmallVector<std::optional<mlir::dhir::IntegerReductionKind>>;
  llvm::DenseMap<Operation *, ReductionKinds> reductionPlan;
  const TaskOpInfo *previous = nullptr;
  for (const auto &task : dependencyGraph.tasks) {
    ReductionKinds kinds(task.writes.size());
    auto indices = task.op->getAttrOfType<DenseI64ArrayAttr>("partialReduce");
    auto attr = task.op->getAttr("partialReduceKinds");
    auto names = dyn_cast_or_null<ArrayAttr>(attr);
    if (attr && (!indices || !names || names.size() != indices.size()))
      return task.op->emitError(
          "invalid partialReduceKinds descriptor length or type");
    llvm::SmallSet<int64_t, 4> seen;
    if (indices)
      for (auto [position, index] : llvm::enumerate(indices.asArrayRef())) {
        if (index < 0 || index >= int64_t(task.writes.size()) ||
            index >= int64_t(task.actualBuffer.size()) ||
            !seen.insert(index).second)
          return task.op->emitError("invalid partialReduce output index");
        if (!names)
          continue; // Legacy DHIR uses SUM.
        auto name = dyn_cast<StringAttr>(names[position]);
        if (!name)
          return task.op->emitError("reduction kind must be a string");
        if (name.getValue() == "legacy_sum")
          continue;
        auto kind = mlir::dhir::parseReductionKind(name.getValue());
        auto type = dyn_cast<MemRefType>(task.writes[index].getType());
        if (!kind || !type || !isa<IntegerType>(type.getElementType()))
          return task.op->emitError("unsupported integer reduction descriptor");
        kinds[index] = kind;
      }
    // planShards verifies that all members of a group are contiguous.
    if (previous && task.shardGroup == previous->shardGroup &&
        (indices != previous->op->getAttr("partialReduce") ||
         kinds != reductionPlan[previous->op]))
      return task.op->emitError(
          "inconsistent reduction descriptors across shards");
    previous = &task;
    reductionPlan[task.op] = std::move(kinds);
  }
  mlir::dhir::OwnershipTransferPlan transferPlan(dependencyGraph, op,
                                                 printOwnership);
  if (failed(transferPlan.build()))
    return failure();

  // Which scheduling level each task belongs to. A level becomes ready
  // when its last source task is reached, then ready levels are emitted
  // in topological order.
  llvm::DenseMap<mlir::Operation *, size_t> taskToLevel;
  std::vector<size_t> levelTasksRemaining(dependencyGraph.levels.size(), 0);
  for (size_t li = 0; li < dependencyGraph.levels.size(); ++li)
    for (auto *task : dependencyGraph.tasksAt(dependencyGraph.levels[li])) {
      taskToLevel[task->op] = li;
      ++levelTasksRemaining[li];
    }

  std::vector<bool> levelEmitted(dependencyGraph.levels.size(), false);
  llvm::DenseMap<size_t, size_t> levelToGuardedGroup;
  for (const auto &[group, plan] : dependencyGraph.guardedGroups)
    for (size_t li : plan.optimisticLevels)
      levelToGuardedGroup[li] = group;
  size_t nextLevelToEmit = 0;

  auto cloneAndMapResults = [&](OpBuilder &builder, Operation &source,
                                IRMapping &valueMapping) {
    Operation *cloned = builder.clone(source, valueMapping);
    for (auto pair : llvm::zip(source.getResults(), cloned->getResults()))
      valueMapping.map(std::get<0>(pair), std::get<1>(pair));
    return cloned;
  };

  // ------------------------------------------------------------------
  // Deferred synchronization.
  //
  // A shard nested in a serial loop is synced once per iteration because
  // its output may feed the next one.  When the replicate lowering has
  // proved the shard slab-local (it sets `deferSync`; see
  // analysis/syncHoisting.h) that is pure waste: the rank only touches
  // its own slab, so one sync after the loop is enough.  The loop op is
  // not addressable while its body is built -- scf.for's body builder
  // runs off an OperationState -- so a frame records the body *block*,
  // collects the levels owing a sync, and is flushed once the rebuilt
  // loop materializes.
  // ------------------------------------------------------------------
  struct DeferFrame {
    Operation *originalLoop = nullptr; // the loop in the schedule IR
    Block *newBody = nullptr;          // the block being filled
    llvm::SmallVector<size_t> levels;  // levels owing a sync
    // True if this loop is a resident-stencil loop where input ghost
    // rows are exchanged inline each iteration and level gathers are
    // deferred until after loop exit. Determined purely from IR properties.
    bool resident = false;
    // Tracks (task, outputIndex) pairs whose intermediate in-loop transfers
    // were elided under RetainOwnedShard, but whose final value must be
    // gathered once after loop exit.
    llvm::SmallVector<std::pair<TaskOpInfo *, size_t>> endpointGathers;
  };
  llvm::SmallVector<DeferFrame> deferFrames;

  // Is `value` defined in `block`, or in a region nested inside it? Asked
  // while `block` is still being filled, so it climbs blocks rather than
  // asking the not-yet-created loop op for its region.
  auto definedInsideBlock = [](Value value, Block *block) -> bool {
    if (!block || !value)
      return false;
    Block *cur = nullptr;
    if (auto arg = dyn_cast<BlockArgument>(value))
      cur = arg.getOwner();
    else if (Operation *def = value.getDefiningOp())
      cur = def->getBlock();
    while (cur) {
      if (cur == block)
        return true;
      Operation *parent = cur->getParentOp();
      cur = parent ? parent->getBlock() : nullptr;
    }
    return false;
  };

  // Could `value` be rebuilt after the loop whose body is `block`? Only
  // pure computation qualifies: a load could observe a later store, and a
  // value that bottoms out in the loop's induction variable or one of its
  // iteration arguments has no meaning outside the loop at all.
  std::function<bool(Value, Block *)> canRematerialize =
      [&](Value value, Block *block) -> bool {
    if (!definedInsideBlock(value, block))
      return true;
    Operation *def = value.getDefiningOp();
    if (!def || def->getNumRegions() || !mlir::isPure(def))
      return false;
    for (Value operand : def->getOperands())
      if (!canRematerialize(operand, block))
        return false;
    return true;
  };

  // May this level's sync move out of `frame`'s loop? Slab locality was
  // settled by the replicate lowering; what is checked here is that the
  // emission can follow — the level defers as a whole, its shape is one a
  // single post-loop exchange still models, and every value the gather
  // needs survives outside the loop.
  auto canHoistLevelSync = [&](const std::vector<TaskOpInfo *> &level,
                               const DeferFrame &frame) -> bool {
    if (level.empty() || !frame.newBody || !frame.originalLoop)
      return false;

    for (TaskOpInfo *task : level) {
      auto taskOp = dyn_cast<dhir::TaskOp>(task->op);
      if (!taskOp)
        return false;

      if (frame.resident) {
        // In resident-stencil loops, input ghost rows are exchanged
        // inline each iteration; only the final full-array gather is
        // deferred. Partial reductions reinitialize private buffers
        // every iteration and cannot be deferred past the loop.
        if (taskOp->hasAttr("partialReduce"))
          return false;

        // Stencil tasks rely on halo exchanges and deferred gathers rather than
        // per-iteration full synchronization. Verify that no undistributed code
        // inside the loop reads the buffer, which would observe stale
        // un-synchronized data.
        for (Value writeOp : task->writes) {
          Value base = uniqueBufferBase(writeOp);
          if (!base ||
              mlir::dhir::hasUndistributedReaderIn(frame.originalLoop, base))
            return false;
        }
      } else {
        // The barrier and the broadcast are per level, so a level
        // that is not uniformly deferrable stays where it is.
        if (!taskOp->hasAttr("deferSync"))
          return false;

        // Partial reductions and standard stencils require immediate
        // per-iteration boundary or accumulation synchronization.
        if (taskOp->hasAttr("partialReduce") || taskOp->hasAttr("stencil"))
          return false;
      }

      // The sync must land after the very loop the legality walk
      // inspected. Levels are released in topological order, which
      // can be a different place than where the task sits.
      if (mlir::dhir::nearestEnclosingSerialLoop(task->op) !=
          frame.originalLoop)
        return false;

      for (Value rangeOperand : taskOp.getRangeOperands())
        if (!canRematerialize(mapping.lookupOrDefault(rangeOperand),
                              frame.newBody))
          return false;

      for (Value writeOp : task->writes) {
        Value buffer = mapping.lookupOrNull(writeOp);
        if (!buffer)
          return false;
        // The gather addresses the base allocation the shard view
        // was carved from; a base created inside the loop dies with
        // the iteration.
        while (auto subview =
                   dyn_cast_or_null<memref::SubViewOp>(buffer.getDefiningOp()))
          buffer = subview.getSource();
        if (definedInsideBlock(buffer, frame.newBody))
          return false;
      }
    }
    return true;
  };

  // Registers an endpoint gather for an output whose recurring in-loop
  // transfers were elided under RetainOwnedShard, ensuring its final observable
  // state is gathered post-loop. Pushes the gather to the outermost enclosing
  // loop where required operands and base allocations remain valid; falls back
  // to in-place gathering if cannot be deferred.
  auto loopEncloses = [](Operation *loop, Operation *op) -> bool {
    for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
      if (p == loop)
        return true;
    return false;
  };

  // Checks whether a loop is statically guaranteed to execute at least once,
  // ensuring deferred post-loop gathers are guarded against zero-trip
  // executions.
  auto provablyRuns = [](Operation *loop) -> bool {
    auto forOp = dyn_cast_or_null<scf::ForOp>(loop);
    if (!forOp)
      return false;
    std::optional<int64_t> lb = getConstantIntValue(forOp.getLowerBound());
    std::optional<int64_t> ub = getConstantIntValue(forOp.getUpperBound());
    std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
    return lb && ub && step && *step > 0 && *lb < *ub;
  };

  auto deferEndpointGather = [&](TaskOpInfo *task, size_t writeIndex) -> bool {
    auto taskOp = dyn_cast<dhir::TaskOp>(task->op);
    if (!taskOp || writeIndex >= task->writes.size())
      return false;

    // Target the outermost enclosing frame to minimize synchronization
    // frequency.
    for (size_t i = 0; i < deferFrames.size(); ++i) {
      DeferFrame &frame = deferFrames[i];
      if (!frame.newBody || !frame.originalLoop)
        continue;
      // Verify that the candidate loop encloses the task operation.
      if (!loopEncloses(frame.originalLoop, task->op))
        continue;

      bool innerLoopsCertain = true;
      for (size_t j = i + 1; j < deferFrames.size(); ++j)
        if (deferFrames[j].originalLoop &&
            loopEncloses(deferFrames[j].originalLoop, task->op) &&
            !provablyRuns(deferFrames[j].originalLoop))
          innerLoopsCertain = false;
      if (!innerLoopsCertain)
        continue; // try a loop further in

      bool feasible = true;
      for (Value rangeOperand : taskOp.getRangeOperands())
        if (!canRematerialize(mapping.lookupOrDefault(rangeOperand),
                              frame.newBody))
          feasible = false;

      Value buffer = mapping.lookupOrNull(task->writes[writeIndex]);
      if (!buffer)
        feasible = false;
      else {
        // The gather targets the base allocation, which must remain live
        // outside the loop.
        while (auto subview =
                   dyn_cast_or_null<memref::SubViewOp>(buffer.getDefiningOp()))
          buffer = subview.getSource();
        if (definedInsideBlock(buffer, frame.newBody))
          feasible = false;
      }
      if (!feasible)
        continue; // try a loop further in

      frame.endpointGathers.emplace_back(task, writeIndex);
      return true;
    }
    return false;
  };

  // The task bodies of one level, each guarded by a rank check. Emitted at
  // whatever the current insertion point is.
  auto emitLevelBodies =
      [&](const std::vector<TaskOpInfo *> &level) -> LogicalResult

  {
    for (auto task : level) {
      auto taskOp = cast<TaskOp>(task->op);
      if (!deviceToIndex.count(taskOp.getTarget()))
        return taskOp.emitError(
            "task target device not found in dhir.target_devices");
      // Validate runtime endpoints against each logical buffer before any
      // owner starts work. Reduction indices refer to bins, not iteration cuts.
      auto bounds = taskOp.getRangeOperands();
      auto axes =
          taskOp->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
      for (auto [index, base] : llvm::enumerate(task->actualBuffer)) {
        int64_t axis = axes[index];
        if (axis < 0)
          continue;
        auto type = cast<MemRefType>(base.getType());
        if (bounds.empty() && !type.isDynamicDim(axis))
          continue;
        auto endpoint = [&](int k) -> Value {
          if (!bounds.empty())
            return mapping.lookupOrDefault(bounds[k]);
          return rewriter.create<arith::ConstantIndexOp>(
              loc, taskOp.getOutRanges()[k]);
        };
        Value first = endpoint(0), last = endpoint(1);
        Value extent = rewriter.create<memref::DimOp>(
            loc, mapping.lookupOrDefault(base), axis);
        Value ordered = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ule, first, last);
        Value fits = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::ule, last, extent);
        Value empty = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::eq, first, last);
        Value nonnegative = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::sge, first,
            rewriter.create<arith::ConstantIndexOp>(loc, 0));
        Value valid = rewriter.create<arith::AndIOp>(
            loc, rewriter.create<arith::AndIOp>(loc, nonnegative, ordered),
            rewriter.create<arith::OrIOp>(loc, empty, fits));
        rewriter.create<cf::AssertOp>(loc, valid,
                                      "invalid CPU shard endpoints");
      }
      auto node = rewriter.create<arith::ConstantIntOp>(
          loc, deviceToIndex[taskOp.getTarget()], 32);
      Value selected = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, rankNode, node);
      auto rankIf = rewriter.create<scf::IfOp>(
          loc, selected, [&](OpBuilder &b, Location loc) {
            IRMapping local = mapping;
            Block &block = taskOp.getBody().front();
            for (auto [arg, value] :
                 llvm::zip(block.getArguments(),
                           llvm::concat<Value>(task->reads, task->writes)))
              local.map(arg, mapping.lookupOrDefault(value));
            for (Operation &child : block.without_terminator())
              b.clone(child, local);
            b.create<scf::YieldOp>(loc);
          });
      rankIf->setAttr("dhir.local_cpu_region", rewriter.getUnitAttr());
    }
    return success();
  };
  auto broadcast = [&](ArrayRef<Value> buffers) {
    SmallVector<TaskOutputRegion> regions;
    for (Value v : buffers)
      regions.push_back({v, 0, true});
    return emitRegionExchange(rewriter, loc, cluster, regions);
  };
  // The barrier, halo exchange, gather and broadcast of one level.
  // `hoistedOutOf` is null at the level's own position. When the sync was
  // deferred it is the body block of the loop it was lifted out of: the
  // shared mapping still holds that loop's in-flight clones, so every
  // value the exchange needs is rebuilt here instead of read from it.
  //
  // `endpointOnly`: when non-null, restricts emission to the specified (task,
  // outputIndex) pairs, gathering each unconditionally as a post-loop endpoint
  // repayment. `deferredAfterLoop`: enclosing loop operation from which this
  // sync was hoisted, allowing post-loop reader analysis (hasReaderAfterLoop)
  // to prune redundant broadcasts.
  //
  // `deferredAfterLoop`, when set, is the SCHEDULE-IR loop this sync was
  // lifted out of, i.e. the proof that we are emitting at a position the
  // broadcast decision was never computed for.  It lets the broadcast site
  // ask the position-specific question (hasReaderAfterLoop) instead of
  // trusting a fact derived at the producer's in-loop position.
  auto createAxisSubview = [&](Value buffer, int64_t partitionDim, Value start,
                               Value size) -> Value {
    auto type = cast<MemRefType>(buffer.getType());
    SmallVector<OpFoldResult> offsets, sizes, strides;
    for (int64_t d = 0; d < type.getRank(); ++d) {
      if (d == partitionDim) {
        offsets.push_back(start);
        sizes.push_back(size);
      } else {
        offsets.push_back(rewriter.getIndexAttr(0));
        sizes.push_back(
            type.isDynamicDim(d)
                ? OpFoldResult(rewriter.create<memref::DimOp>(loc, buffer, d))
                : OpFoldResult(rewriter.getIndexAttr(type.getDimSize(d))));
      }
      strides.push_back(rewriter.getIndexAttr(1));
    }
    return rewriter.create<memref::SubViewOp>(loc, buffer, offsets, sizes,
                                              strides);
  };

  using EndpointList = llvm::SmallVectorImpl<std::pair<TaskOpInfo *, size_t>>;
  auto emitLevelSync =
      [&](const std::vector<TaskOpInfo *> &level, Block *hoistedOutOf,
          const EndpointList *endpointOnly = nullptr,
          Operation *deferredAfterLoop = nullptr,
          const llvm::DenseSet<Value> *forceBroadcastBases = nullptr,
          bool allowEndpointDefer = true) -> LogicalResult {
    llvm::SmallVector<Value> toBroadcast;

    llvm::DenseMap<Value, Value> rematerialized;
    std::function<Value(Value)> rematerialize = [&](Value value) -> Value {
      if (!definedInsideBlock(value, hoistedOutOf))
        return value;
      if (Value cached = rematerialized.lookup(value))
        return cached;
      Operation *def = value.getDefiningOp();
      if (!def || def->getNumRegions() || !mlir::isPure(def))
        return Value();
      IRMapping operandMap;
      for (Value operand : def->getOperands()) {
        Value outer = rematerialize(operand);
        if (!outer)
          return Value();
        operandMap.map(operand, outer);
      }
      Operation *cloned = rewriter.clone(*def, operandMap);
      for (auto pair : llvm::zip(def->getResults(), cloned->getResults()))
        rematerialized[std::get<0>(pair)] = std::get<1>(pair);
      return rematerialized.lookup(value);
    };

    // A schedule value in a form that is usable at this insertion
    // point. Null only when a deferred sync needs something the loop
    // cannot give up, which the hoist check should already have
    // refused.
    auto syncValue = [&](Value original) -> Value {
      Value mapped = mapping.lookupOrDefault(original);
      if (!hoistedOutOf)
        return mapped;
      return rematerialize(mapped);
    };

    rewriter.create<mpi::Barrier>(loc, retVal, cluster.comm);

    // Communication code
    auto tag = rewriter.create<mlir::arith::ConstantOp>(
        loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(0));

    auto getTaskNodeIndex = [&](dhir::TaskOp taskOp) -> std::optional<int> {
      auto it = deviceToIndex.find(taskOp.getTarget());
      if (it == deviceToIndex.end())
        return std::nullopt;
      return it->second;
    };

    auto getTaskRange = [&](dhir::TaskOp taskOp) {
      std::pair<Value, Value> range;
      auto rangeOperands = taskOp.getRangeOperands();
      if (rangeOperands.size() == 2) {
        range.first = syncValue(rangeOperands[0]);
        range.second = syncValue(rangeOperands[1]);
      } else {
        ArrayRef<int64_t> staticRange = taskOp.getOutRanges();
        range.first =
            rewriter.create<arith::ConstantIndexOp>(loc, staticRange[0]);
        range.second =
            rewriter.create<arith::ConstantIndexOp>(loc, staticRange[1]);
      }
      return range;
    };

    auto emitNeighborTransfer = [&](int senderNode, int receiverNode,
                                    Value sendView, Value recvView) {
      Value senderIndex =
          rewriter.create<arith::ConstantIndexOp>(loc, senderNode);
      Value receiverIndex =
          rewriter.create<arith::ConstantIndexOp>(loc, receiverNode);
      Value senderRank = rewriter.create<memref::LoadOp>(
          loc, nodeToRankMap, ValueRange{senderIndex});
      Value receiverRank = rewriter.create<memref::LoadOp>(
          loc, nodeToRankMap, ValueRange{receiverIndex});
      Value isSender = rewriter.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                      arith::CmpIPredicate::eq,
                                                      cluster.rank, senderRank);
      Value isReceiver = rewriter.create<arith::CmpIOp>(
          loc, rewriter.getI1Type(), arith::CmpIPredicate::eq, cluster.rank,
          receiverRank);

      auto ifOp = rewriter.create<scf::IfOp>(loc, TypeRange{}, isSender, true);
      ifOp.getThenBodyBuilder(rewriter.getListener())
          .create<mpi::SendOp>(loc, retVal, sendView, tag.getResult(),
                               receiverRank, cluster.comm)
          ->setAttr("dhir.strided", rewriter.getUnitAttr());
      OpBuilder elseBuilder = ifOp.getElseBodyBuilder(rewriter.getListener());
      auto recvIf =
          elseBuilder.create<scf::IfOp>(loc, TypeRange{}, isReceiver, true);
      recvIf.getThenBodyBuilder(elseBuilder.getListener())
          .create<mpi::RecvOp>(loc, retVal, recvView, tag.getResult(),
                               senderRank, cluster.comm)
          ->setAttr("dhir.strided", rewriter.getUnitAttr());
      (void)recvIf.getElseBodyBuilder(elseBuilder.getListener());
    };

    // A stencil task keeps its input buffer in global coordinates and
    // writes only its owned output slab. Exchange the newly written
    // boundary slabs with adjacent owners before the gather so the next
    // stencil step can read its +/- halo directly from the local base
    // buffer. Blocking transfers are emitted as two ordered handshakes
    // per boundary, avoiding a send/send deadlock.
    bool emittedHaloExchange = false;
    for (TaskOpInfo *rightInfo : level) {
      // The stencil boundary (output) exchange belongs to the inline,
      // per-level sync only.  When this sync has been hoisted to run
      // *after* a serial loop (resident-stencil loop), the correct
      // per-iteration exchange -- of the stencil INPUT ghosts, which is
      // what the next step actually reads -- was already emitted inside
      // the loop by emitStencilInputHalo.  Repeating an output exchange
      // here would be dead work on a value nothing reads after the loop.
      if (hoistedOutOf)
        break;
      auto rightTask = dyn_cast<dhir::TaskOp>(rightInfo->op);
      if (!rightTask || !rightTask->hasAttr("stencil"))
        continue;
      std::optional<int> rightNode = getTaskNodeIndex(rightTask);
      if (!rightNode || *rightNode == 0)
        continue;

      auto rightRepId = rightTask->getAttrOfType<IntegerAttr>("repId");
      TaskOpInfo *leftInfo = nullptr;
      dhir::TaskOp leftTask;
      for (TaskOpInfo *candidateInfo : level) {
        auto candidate = dyn_cast<dhir::TaskOp>(candidateInfo->op);
        if (!candidate || !candidate->hasAttr("stencil") ||
            candidate->getAttrOfType<IntegerAttr>("repId") != rightRepId)
          continue;
        std::optional<int> candidateNode = getTaskNodeIndex(candidate);
        if (candidateNode && *candidateNode == *rightNode - 1) {
          leftInfo = candidateInfo;
          leftTask = candidate;
          break;
        }
      }
      if (!leftInfo)
        continue;

      int64_t partitionDim =
          rightTask->getAttrOfType<IntegerAttr>("stencilPartitionDim").getInt();
      int64_t leftHaloRight =
          leftTask->getAttrOfType<IntegerAttr>("haloRight").getInt();
      int64_t rightHaloLeft =
          rightTask->getAttrOfType<IntegerAttr>("haloLeft").getInt();
      auto leftRange = getTaskRange(leftTask);
      auto rightRange = getTaskRange(rightTask);
      Value leftChunk = rewriter.create<arith::SubIOp>(loc, leftRange.second,
                                                       leftRange.first);
      Value rightChunk = rewriter.create<arith::SubIOp>(loc, rightRange.second,
                                                        rightRange.first);

      size_t outputCount = std::min(leftTask.getActualBuffer().size(),
                                    rightTask.getActualBuffer().size());
      auto leftDims =
          leftTask->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
      auto rightDims =
          rightTask->getAttrOfType<DenseI64ArrayAttr>("outputPartitionDims");
      for (size_t output = 0; output < outputCount; ++output) {
        if (!leftDims || !rightDims || leftDims[output] != partitionDim ||
            rightDims[output] != partitionDim ||
            leftTask.getActualBuffer()[output] !=
                rightTask.getActualBuffer()[output])
          continue;

        Value baseBuffer = syncValue(leftTask.getActualBuffer()[output]);
        if (rightHaloLeft > 0) {
          Value requested =
              rewriter.create<arith::ConstantIndexOp>(loc, rightHaloLeft);
          Value width =
              rewriter.create<arith::MinUIOp>(loc, requested, leftChunk);
          Value start =
              rewriter.create<arith::SubIOp>(loc, leftRange.second, width);
          Value sendView =
              createAxisSubview(baseBuffer, partitionDim, start, width);
          Value recvView =
              createAxisSubview(baseBuffer, partitionDim, start, width);
          emitNeighborTransfer(*rightNode - 1, *rightNode, sendView, recvView);
          emittedHaloExchange = true;
        }
        if (leftHaloRight > 0) {
          Value requested =
              rewriter.create<arith::ConstantIndexOp>(loc, leftHaloRight);
          Value width =
              rewriter.create<arith::MinUIOp>(loc, requested, rightChunk);
          Value start = rightRange.first;
          Value sendView =
              createAxisSubview(baseBuffer, partitionDim, start, width);
          Value recvView =
              createAxisSubview(baseBuffer, partitionDim, start, width);
          emitNeighborTransfer(*rightNode, *rightNode - 1, sendView, recvView);
          emittedHaloExchange = true;
        }
      }
    }
    if (emittedHaloExchange)
      rewriter.create<mpi::Barrier>(loc, retVal, cluster.comm);

    // -------- Allgatherv eligibility pre-pass (read-only) -----------
    // A buffer gathered from every node and then broadcast back to
    // every node is exactly MPI_Allgatherv, and fusing the two legs
    // removes the root as a serial bottleneck on both -- the primary
    // Order 9 win for cfd, whose `variables` buffer is assembled once
    // per Runge-Kutta stage (6000x).
    //
    // This pass only DECIDES; it emits nothing, so a buffer it rejects
    // keeps the exact gather+broadcast IR it had before.  The gates are
    // deliberately strict, because a wrong decision here is a silent
    // wrong answer or a deadlock, not a crash:
    //   * per-iteration in-loop sync only (deferFrames non-empty) and
    //     never an after-loop / endpoint gather -- those deliberately
    //     assemble on the root without broadcasting (jacobi2d, D1), and
    //     an allgatherv would re-ship the array the hasReaderAfterLoop
    //     fix removed;
    //   * dim-0 partition of an identity-layout buffer of rank 1..3, so
    //     each shard is a contiguous slab and rank-order concatenation
    //     reproduces the whole array;
    //   * genuinely broadcast to all (needsAllRanksBroadcast or the
    //     needBroadcast attribute), never RetainOwnedShard;
    //   * EVERY node contributes exactly one shard.  A missing node
    //     would leave an unwritten gap in the assembled buffer, so a
    //     partial cover disqualifies the buffer and it falls back to
    //     the guarded gather + broadcast.
    // Any disqualifying write to a base disqualifies the whole base.
    llvm::MapVector<Value, AllgathervEntry> allgathervPlan;
    const bool allgathervContext =
        !endpointOnly && !deferredAfterLoop && !deferFrames.empty();
    if (allgathervContext) {
      llvm::DenseSet<Value> disqualified;
      llvm::MapVector<Value, AllgathervEntry> cand;
      auto baseOf = [&](Value buf, int64_t partDim, bool &badView) {
        Value base = buf;
        while (Operation *def = base.getDefiningOp()) {
          auto sv = dyn_cast<memref::SubViewOp>(def);
          if (!sv)
            break;
          for (OpFoldResult s : sv.getMixedStrides())
            if (getConstantIntValue(s) != std::optional<int64_t>(1))
              badView = true;
          for (auto [dim, off] : llvm::enumerate(sv.getMixedOffsets()))
            if ((int64_t)dim != partDim &&
                getConstantIntValue(off) != std::optional<int64_t>(0))
              badView = true;
          base = sv.getSource();
        }
        return base;
      };
      for (auto task : level) {
        auto taskOp = dyn_cast<mlir::dhir::TaskOp>(task->op);
        if (!taskOp)
          continue;
        auto nodeOpt = getTaskNodeIndex(taskOp);
        if (!nodeOpt || *nodeOpt < 0 || *nodeOpt >= numNodes)
          continue;
        int nodeIdx = *nodeOpt;
        llvm::SmallVector<int64_t, 4> partDims(task->writes.size(), 0);
        if (auto d = taskOp->getAttrOfType<mlir::DenseI64ArrayAttr>(
                "outputPartitionDims"))
          if (d.size() == task->writes.size())
            partDims.assign(d.asArrayRef().begin(), d.asArrayRef().end());
        llvm::SmallVector<int64_t, 4> preduce;
        if (auto r =
                taskOp->getAttrOfType<mlir::DenseI64ArrayAttr>("partialReduce"))
          preduce.assign(r.asArrayRef().begin(), r.asArrayRef().end());
        for (auto [wi, writeOp] : llvm::enumerate(task->writes)) {
          if (endpointOnly &&
              !llvm::is_contained(*endpointOnly,
                                  std::make_pair(task, (size_t)wi)))
            continue;
          Value buf = mapping.lookupOrNull(writeOp);
          if (!buf)
            continue;
          bool badView = false;
          Value base = baseOf(buf, partDims[wi], badView);
          auto disq = [&] { disqualified.insert(base); };
          auto bt = dyn_cast<MemRefType>(base.getType());
          if (llvm::is_contained(preduce, (int64_t)wi) || partDims[wi] != 0 ||
              badView || !bt || !bt.getLayout().isIdentity() ||
              bt.getRank() < 1 || bt.getRank() > 3) {
            disq();
            continue;
          }
          auto own = transferPlan.lookup(task->op, wi).ownership;
          BoolAttr nb = mlir::dyn_cast_or_null<BoolAttr>(
              taskOp->getAttr("needBroadcast"));
          bool wantBcast = (nb && nb.getValue()) || own.needsAllRanksBroadcast;
          if (own.kind == mlir::dhir::OwnershipKind::RetainOwnedShard ||
              !wantBcast) {
            disq();
            continue;
          }
          AllgathervEntry &e = cand[base];
          if (e.present.empty()) {
            e.startByNode.assign(numNodes, Value());
            e.sizeByNode.assign(numNodes, Value());
            e.present.assign(numNodes, false);
          }
          if (e.present[nodeIdx]) // two shards, same node: ambiguous
            disq();
          e.present[nodeIdx] = true;
          // Node 0 owns the first shard: its start is the loop
          // lower bound.  Record whether that is a constant 0 --
          // the origin-coverage test.
          if (nodeIdx == 0) {
            e.sawNode0 = true;
            auto ro = taskOp.getRangeOperands();
            if (ro.size() == 2)
              e.originZero =
                  (getConstantIntValue(ro[0]) == std::optional<int64_t>(0));
            else {
              ArrayRef<int64_t> sr = taskOp.getOutRanges();
              e.originZero = (sr.size() >= 1 && sr[0] == 0);
            }
          }
        }
      }
      for (auto &kv : cand) {
        if (disqualified.count(kv.first))
          continue;
        // Full node cover AND the partition begins at the buffer
        // origin.  Without originZero the assembled shards would
        // not cover the leading prefix, and an all-gather would
        // silently disagree with the broadcast it replaces.
        if (kv.second.sawNode0 && kv.second.originZero &&
            llvm::all_of(kv.second.present, [](bool p) { return p; }))
          allgathervPlan.insert(kv);
      }
    }

    for (auto task : level) {
      auto taskOp = dyn_cast<mlir::dhir::TaskOp>(task->op);
      Attribute targetDevice = taskOp.getTarget();

      if (!deviceToIndex.count(targetDevice)) {
        taskOp.emitError("target device is not present in dhir.target_devices");
        return failure();
      }

      int targetNodeIdx = deviceToIndex[targetDevice];

      llvm::ArrayRef outRanges = taskOp.getOutRanges();
      llvm::SmallVector<int64_t, 4> outputPartitionDims(task->writes.size(), 0);
      if (auto dimsAttr = taskOp->getAttrOfType<mlir::DenseI64ArrayAttr>(
              "outputPartitionDims")) {
        if (dimsAttr.size() != task->writes.size()) {
          taskOp.emitError("outputPartitionDims must match task outputs");
          return failure();
        }
        outputPartitionDims.assign(dimsAttr.asArrayRef().begin(),
                                   dimsAttr.asArrayRef().end());
      }

      // Which of this task's write operands are reduction targets
      // rather than row slabs.  Recorded by the replicate lowering.
      llvm::SmallVector<int64_t, 4> partialReduceWriteIdx;
      if (auto reduceAttr =
              taskOp->getAttrOfType<mlir::DenseI64ArrayAttr>("partialReduce"))
        partialReduceWriteIdx.assign(reduceAttr.asArrayRef().begin(),
                                     reduceAttr.asArrayRef().end());

      // Get the base buffer from mapping (now subviews are in mapping!)
      for (auto [writeIndex, writeOp] : llvm::enumerate(task->writes)) {
        // An endpoint pass owes a gather to specific outputs only;
        // everything else in the level was already synchronized at
        // its own position inside the loop.
        if (endpointOnly &&
            !llvm::is_contained(*endpointOnly,
                                std::make_pair(task, (size_t)writeIndex)))
          continue;

        Value buffer = mapping.lookupOrNull(writeOp);

        if (!buffer) {
          llvm::errs() << "ERROR: Buffer not found in mapping\n";
          return failure();
        }

        // Combine shard partials using the validated reduction descriptor
        // (legacy SUM if unset).
        Value origWriteBase =
            writeIndex < taskOp.getActualBuffer().size()
                ? uniqueBufferBase(taskOp.getActualBuffer()[writeIndex])
                : uniqueBufferBase(writeOp);
        bool forceAliasSync =
            dependencyGraph.requireRefresh.contains(origWriteBase) ||
            (forceBroadcastBases &&
             forceBroadcastBases->contains(origWriteBase));

        if (llvm::is_contained(partialReduceWriteIdx, (int64_t)writeIndex)) {
          Value actualOut = syncValue(taskOp.getActualBuffer()[writeIndex]);

          Value reduceRootIdx = rewriter.create<arith::ConstantIndexOp>(loc, 0);
          Value reduceRootRank = rewriter.create<memref::LoadOp>(
              loc, nodeToRankMap, ValueRange{reduceRootIdx});
          Value isReduceRoot = rewriter.create<arith::CmpIOp>(
              loc, rewriter.getI1Type(), arith::CmpIPredicate::eq, cluster.rank,
              reduceRootRank);

          if (targetNodeIdx == 0) {
            auto copyIf = rewriter.create<mlir::scf::IfOp>(
                loc, mlir::TypeRange{}, isReduceRoot, true);
            copyIf.getThenBodyBuilder(rewriter.getListener())
                .create<memref::CopyOp>(loc, buffer, actualOut);
            (void)copyIf.getElseBodyBuilder(rewriter.getListener());
          } else {
            Value reduceOwnerIdx =
                rewriter.create<arith::ConstantIndexOp>(loc, targetNodeIdx);
            Value reduceOwnerRank = rewriter.create<memref::LoadOp>(
                loc, nodeToRankMap, ValueRange{reduceOwnerIdx});
            Value isReduceOwner = rewriter.create<arith::CmpIOp>(
                loc, rewriter.getI1Type(), arith::CmpIPredicate::eq,
                cluster.rank, reduceOwnerRank);

            auto recvIf = rewriter.create<mlir::scf::IfOp>(
                loc, mlir::TypeRange{}, isReduceRoot, true);
            OpBuilder thenBuilder =
                recvIf.getThenBodyBuilder(rewriter.getListener());
            Value incoming = createMirrorBuffer(thenBuilder, loc, buffer);
            if (!incoming)
              return taskOp.emitError(
                  "partialReduce receive buffer requires an identity layout");
            thenBuilder
                .create<mlir::mpi::RecvOp>(loc, retVal, incoming,
                                           tag.getResult(), reduceOwnerRank,
                                           cluster.comm)
                ->setAttr("dhir.strided", rewriter.getUnitAttr());
            emitElementwiseAccumulate(thenBuilder, loc, actualOut, incoming,
                                      reductionPlan[task->op][writeIndex]);
            thenBuilder.create<memref::DeallocOp>(loc, incoming);

            OpBuilder elseBuilder =
                recvIf.getElseBodyBuilder(rewriter.getListener());
            auto sendIf = elseBuilder.create<mlir::scf::IfOp>(
                loc, mlir::TypeRange{}, isReduceOwner, true);
            sendIf.getThenBodyBuilder(elseBuilder.getListener())
                .create<mlir::mpi::SendOp>(loc, retVal, buffer, tag.getResult(),
                                           reduceRootRank, cluster.comm)
                ->setAttr("dhir.strided", rewriter.getUnitAttr());
            (void)sendIf.getElseBodyBuilder(elseBuilder.getListener());
          }

          BoolAttr reduceBroadcast =
              mlir::dyn_cast<mlir::BoolAttr>(taskOp->getAttr("needBroadcast"));
          if (forceAliasSync ||
              (reduceBroadcast && reduceBroadcast.getValue())) {
            auto actualTy = dyn_cast<MemRefType>(actualOut.getType());
            if (!actualTy || !actualTy.getLayout().isIdentity() ||
                actualOut.getDefiningOp<memref::SubViewOp>())
              return taskOp.emitError(
                  "cannot broadcast partialReduce output through a subview "
                  "or non-identity layout");
            toBroadcast.push_back(actualOut);
          }
          continue;
        }

        // -------- Per-output ownership decision (alias-aware) -----
        // Decide whether this shard even has to move.  Only a
        // provably same-owner, loop-carried intermediate is kept in
        // place; everything else keeps the existing
        // assemble-then-maybe-broadcast path below.
        //
        // Keeping the shard in place removes the RECURRING
        // transfer, not the result: when the buffer is observable
        // outside the schedule, the version the last iteration
        // leaves behind still has to be assembled, so this records
        // one endpoint gather to emit after the enclosing loop.  If
        // that cannot be arranged we fall through and gather here,
        // exactly as the pre-elision compiler did.
        //
        // An endpoint pass is that repayment and must not consult
        // the decision again -- it would elide the same output a
        // second time.
        // Kept in scope down to the broadcast site below, which has
        // to honour it rather than re-deriving intent from the
        // task-wide needBroadcast attribute.
        mlir::dhir::OutputOwnership ownership;
        if (!endpointOnly) {
          const auto &planned = transferPlan.lookup(task->op, writeIndex);
          ownership = planned.ownership;
          if (printOwnership)
            llvm::errs() << "[ownership] repId=" << task->repId << " out#"
                         << writeIndex << " -> "
                         << mlir::dhir::ownershipKindName(ownership.kind)
                         << " (" << ownership.reason << ")\n";

          if (planned.elide && !forceAliasSync)
            continue; // Private, or a later matching writer owes the gather.

          if (!forceAliasSync &&
              ownership.kind == mlir::dhir::OwnershipKind::RetainOwnedShard) {
            Value ownedLogical = writeIndex < taskOp.getActualBuffer().size()
                                     ? taskOp.getActualBuffer()[writeIndex]
                                     : writeOp;
            bool observable = mlir::dhir::isObservableOutput(
                task->op, uniqueBufferBase(ownedLogical));
            if (!observable)
              // A private intermediate: every rank already
              // holds exactly the slab its same-owner
              // consumer reads, and nothing outside can see
              // the final version.  Skip gather and
              // broadcast, as before.
              continue;
            if (!hoistedOutOf && allowEndpointDefer &&
                deferEndpointGather(task, writeIndex))
              // Elided here, assembled once after the loop.
              continue;
            // Already past the loop, or the gather cannot be
            // moved out of it: assemble in place.
          }
        }
        Value sourceBuffer = buffer;

        // Unwrap subviews to get base buffer.
        //
        // The gather below is then rebuilt from raw loop ranges
        // with unit strides and a zero offset on every
        // non-partition axis, in the BASE allocation's
        // coordinates.  That is only the same memory the task
        // wrote when each peeled view was an identity slab.  Peel
        // a view with a non-zero offset or a non-unit stride and
        // the two disagree: view_gather.mlir computes through
        // %subview[2][4][2] -> strided<[2], offset: 2>, so its
        // shard writes a[6] and a[8], while the gather built on
        // %arg0 addresses a[2] and a[3] -- it misses the results
        // AND clobbers root-owned a[2].  (Older soundness finding
        // 5, named a prerequisite for orders 2 and 3.)
        //
        // Conservative fix: notice that a non-identity view was
        // peeled and REFUSE to build the raw-base gather, rather
        // than emit a transfer at the wrong addresses.
        bool peeledNonIdentityView = false;
        while (auto defOp = sourceBuffer.getDefiningOp()) {
          auto subviewOp = mlir::dyn_cast<memref::SubViewOp>(defOp);
          if (!subviewOp)
            break;
          for (OpFoldResult stride : subviewOp.getMixedStrides())
            if (getConstantIntValue(stride) != std::optional<int64_t>(1))
              peeledNonIdentityView = true;
          // A non-zero offset on any axis OTHER than the
          // partition axis shifts the gather's address; the
          // partition axis is re-derived from the shard range
          // below, so an offset there is expected and fine.
          llvm::SmallVector<OpFoldResult> peeledOffsets =
              subviewOp.getMixedOffsets();
          for (auto [dim, offset] : llvm::enumerate(peeledOffsets))
            if ((int64_t)dim != outputPartitionDims[writeIndex] &&
                getConstantIntValue(offset) != std::optional<int64_t>(0))
              peeledNonIdentityView = true;
          sourceBuffer = subviewOp.getSource();
        }
        if (peeledNonIdentityView) {
          taskOp.emitError("cannot gather this output: its shard is a view "
                           "with a non-unit stride or a shifted offset, and "
                           "the gather would address the base allocation in "
                           "different coordinates than the task wrote "
                           "(soundness finding 5). Transfer the logical view "
                           "in its own coordinates instead");
          return failure();
        }

        auto sourceType = cast<MemRefType>(sourceBuffer.getType());
        // The gather addresses this base allocation after the loop
        // the sync was lifted out of, so it has to outlive it.
        if (hoistedOutOf && definedInsideBlock(sourceBuffer, hoistedOutOf)) {
          taskOp.emitError("gather base buffer is defined inside "
                           "the loop this task's sync was "
                           "deferred past");
          return failure();
        }
        int64_t sourceRank = sourceType.getRank();
        int64_t partitionDim = outputPartitionDims[writeIndex];
        if (partitionDim < 0 || partitionDim >= sourceRank) {
          taskOp.emitError("invalid output partition dimension for gather");
          return failure();
        }

        SmallVector<OpFoldResult> offsets;
        SmallVector<OpFoldResult> sizes;
        SmallVector<OpFoldResult> strides;

        // A shard whose partition was decided at run time carries
        // its (start, end) range as operands; otherwise the range
        // is the compile-time attribute as before.
        OpFoldResult rangeStart;
        OpFoldResult rangeSize;
        auto shardRangeOps = taskOp.getRangeOperands();
        if (shardRangeOps.size() == 2) {
          // These operands are defined in the schedule body that
          // is being replaced, so they must be carried through
          // the value mapping into the emitted function.
          Value shardStart = syncValue(shardRangeOps[0]);
          Value shardEnd = syncValue(shardRangeOps[1]);
          if (!shardStart || !shardEnd) {
            taskOp.emitError("shard range cannot be rebuilt "
                             "outside the loop this task's sync "
                             "was deferred past");
            return failure();
          }
          rangeStart = shardStart;
          Value spanLen =
              rewriter.create<arith::SubIOp>(loc, shardEnd, shardStart);
          rangeSize = spanLen;
        } else {
          rangeStart = rewriter.getIndexAttr(outRanges[0]);
          rangeSize = rewriter.getIndexAttr(outRanges[1] - outRanges[0]);
        }

        // If this base is being fused into an MPI_Allgatherv,
        // record this node's shard offset/size and skip both the
        // guarded point-to-point gather AND the later broadcast
        // push.  The range values were just computed above exactly
        // as the gather would use them, so the collective moves the
        // same memory; the collective itself is emitted once, after
        // this loop, at un-guarded block depth (all ranks reach it).
        {
          auto planIt = allgathervPlan.find(sourceBuffer);
          if (planIt != allgathervPlan.end()) {
            Value startV = materializeOpFoldResult(rangeStart, rewriter);
            Value sizeV = materializeOpFoldResult(rangeSize, rewriter);
            planIt->second.startByNode[targetNodeIdx] = startV;
            planIt->second.sizeByNode[targetNodeIdx] = sizeV;
            continue;
          }
        }

        if (sourceRank < 1 || sourceRank > 3) {
          llvm::errs() << "[Error] Unsupported Memref rank\n";
          return failure();
        }
        for (int64_t d = 0; d < sourceRank; ++d) {
          if (d == partitionDim) {
            offsets.push_back(rangeStart);
            sizes.push_back(rangeSize);
          } else {
            offsets.push_back(rewriter.getIndexAttr(0));
            sizes.push_back(sourceType.isDynamicDim(d)
                                ? OpFoldResult(rewriter.create<memref::DimOp>(
                                      loc, sourceBuffer, d))
                                : OpFoldResult(rewriter.getIndexAttr(
                                      sourceType.getDimSize(d))));
          }
          strides.push_back(rewriter.getIndexAttr(1));
        }

        Value subBuffer = rewriter.create<memref::SubViewOp>(
            loc, sourceBuffer, offsets, sizes, strides);

        // gather non-root results onto node 0
        if (targetNodeIdx != 0) {
          Value rootNodeIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
          Value rootRank = rewriter.create<memref::LoadOp>(
              loc, nodeToRankMap, ValueRange{rootNodeIndex});

          Value ownerNodeIndex =
              rewriter.create<arith::ConstantIndexOp>(loc, targetNodeIdx);
          Value ownerRank = rewriter.create<memref::LoadOp>(
              loc, nodeToRankMap, ValueRange{ownerNodeIndex});

          auto isRoot = rewriter.create<arith::CmpIOp>(
              loc, rewriter.getI1Type(), arith::CmpIPredicate::eq, cluster.rank,
              rootRank);
          auto isOwner = rewriter.create<arith::CmpIOp>(
              loc, rewriter.getI1Type(), arith::CmpIPredicate::eq, cluster.rank,
              ownerRank);

          auto ifOp = rewriter.create<mlir::scf::IfOp>(loc, mlir::TypeRange{},
                                                       isRoot, true);
          OpBuilder thenBuilder =
              ifOp.getThenBodyBuilder(rewriter.getListener());
          OpBuilder elseBuilder =
              ifOp.getElseBodyBuilder(rewriter.getListener());

          thenBuilder
              .create<mlir::mpi::RecvOp>(loc, retVal, subBuffer,
                                         tag.getResult(), ownerRank,
                                         cluster.comm)
              ->setAttr("dhir.strided", rewriter.getUnitAttr());

          auto sendIf = elseBuilder.create<mlir::scf::IfOp>(
              loc, mlir::TypeRange{}, isOwner, true);
          auto sendBuilder =
              sendIf.getThenBodyBuilder(elseBuilder.getListener());
          sendBuilder
              .create<mlir::mpi::SendOp>(loc, retVal, subBuffer,
                                         tag.getResult(), rootRank,
                                         cluster.comm)
              ->setAttr("dhir.strided", rewriter.getUnitAttr());
          (void)sendIf.getElseBodyBuilder(elseBuilder.getListener());
        }

        // Broadcast.
        //
        // needBroadcast is a TASK-WIDE attribute set by
        // broadcastAnalysis.  The ownership decision above is
        // per-output and alias-aware, and it was being computed and
        // then thrown away here: OutputOwnership::needsRootGather
        // and ::needsAllRanksBroadcast had no readers at all
        // repo-wide, so a MaterializeOnAllRanks decision reached
        // through an alias (a memref.cast, a subview) was silently
        // overridden by needBroadcast = false, the gather ran, and
        // no broadcast followed -- a consumer on another node then
        // read stale data.  This is also the still-open older
        // soundness finding 4, named a prerequisite for orders 2
        // and 3.  Honour whichever of the two asks for the
        // broadcast.
        BoolAttr needBroadcast =
            mlir::dyn_cast<mlir::BoolAttr>(taskOp->getAttr("needBroadcast"));
        bool wantBroadcast = (needBroadcast && needBroadcast.getValue()) ||
                             ownership.needsAllRanksBroadcast || forceAliasSync;

        // ...but both of those were decided at the PRODUCER's
        // position, inside the loop.  When this sync has been
        // deferred, it is being emitted after the loop instead, and
        // the reader that justified the broadcast is in most cases
        // the next iteration -- which does not exist any more.
        //
        // jacobi2d is the whole of the argument: its two terminal
        // materializations gather a 649x1300 shard each and then
        // broadcast the FULL memref<?x1300xf32> to every rank, ~13.5
        // MB of the kernel's remaining payload, at a point where the
        // schedule holds nothing after the loop but its terminator.
        // The gather is the externally observable result and stays;
        // the broadcast ships it to ranks that provably never look
        // at it again.
        //
        // Only a buffer with NO reachable reference after the loop
        // qualifies, so the surviving consumer is the caller -- and
        // assembling an observable terminal output on the root is
        // already this compiler's contract, the same one the
        // endpoint gathers below (`!endpointOnly`) have been keeping
        // since the elision was repaid.  Anything else, including
        // anything unprovable, keeps the broadcast.
        if (wantBroadcast && deferredAfterLoop && !forceAliasSync) {
          Value terminalBase = uniqueBufferBase(writeOp);
          if (terminalBase && !mlir::dhir::hasReaderAfterLoop(deferredAfterLoop,
                                                              terminalBase)) {
            wantBroadcast = false;
            if (printOwnership)
              llvm::errs() << "[ownership] repId=" << task->repId << " out#"
                           << writeIndex
                           << " -> terminal gather only (deferred past"
                              " the loop; no reference to this buffer"
                              " survives it)\n";
          }
        }
        // An endpoint gather repays an elision that was justified
        // by "no task and no undistributed reader needs this
        // buffer anywhere else".  Assembling it on the root is
        // therefore enough; a broadcast would ship a whole array
        // to ranks that provably never read it.
        if (!endpointOnly && wantBroadcast)
          // The gather above has assembled this task's shard in
          // sourceBuffer on the root.  Broadcast the assembled
          // base allocation, never a shard view: shard views
          // lose the partition axis and cannot be concatenated
          // correctly for column or higher-rank partitions.
          toBroadcast.push_back(sourceBuffer);
      }
    }

    if (failed(broadcast(toBroadcast)))
      return failure();
    for (auto &kv : allgathervPlan) {
      auto &e = kv.second;
      if (!llvm::all_of(e.startByNode, [](Value v) { return bool(v); }) ||
          !llvm::all_of(e.sizeByNode, [](Value v) { return bool(v); }))
        return op.emitError("missing allgather shard");
      if (failed(emitShardAllgather(rewriter, loc, cluster, kv.first,
                                    e.startByNode, e.sizeByNode)))
        return failure();
    }
    return success();
  };

  // ------------------------------------------------------------------
  // Resident-stencil per-iteration input halo exchange.
  //
  // Stencil tasks read loop-carried state arrays with halos. While local
  // owned slabs are updated in place, ghost rows residing on adjacent
  // ranks become stale. This helper emits inline point-to-point transfers
  // for boundary ghost rows at the beginning of each loop iteration,
  // preceding task body execution, avoiding full-array transfers.
  //
  // Views are constructed on the input base buffer in global coordinates
  // along the partitioned dimension, with exchange widths clamped to
  // neighbor slab boundaries to prevent out-of-bounds reads.
  // ------------------------------------------------------------------
  auto emitStencilInputHalo = [&](const std::vector<TaskOpInfo *> &level,
                                  Operation *originalLoop) -> LogicalResult {
    bool anyStencil = false;
    for (TaskOpInfo *info : level)
      if (auto t = dyn_cast<dhir::TaskOp>(info->op))
        if (t->hasAttr("stencil")) {
          anyStencil = true;
          break;
        }
    if (!anyStencil)
      return success();

    auto tag = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32Type(), rewriter.getI32IntegerAttr(0));

    auto nodeIndexOf = [&](dhir::TaskOp t) -> std::optional<int> {
      auto it = deviceToIndex.find(t.getTarget());
      if (it == deviceToIndex.end())
        return std::nullopt;
      return it->second;
    };
    auto taskRange = [&](dhir::TaskOp t) -> std::pair<Value, Value> {
      auto ro = t.getRangeOperands();
      if (ro.size() == 2)
        return {mapping.lookupOrDefault(ro[0]), mapping.lookupOrDefault(ro[1])};
      ArrayRef<int64_t> sr = t.getOutRanges();
      return {rewriter.create<arith::ConstantIndexOp>(loc, sr[0]),
              rewriter.create<arith::ConstantIndexOp>(loc, sr[1])};
    };
    auto neighborTransfer = [&](int senderNode, int receiverNode,
                                Value sendView, Value recvView) {
      Value sIdx = rewriter.create<arith::ConstantIndexOp>(loc, senderNode);
      Value rIdx = rewriter.create<arith::ConstantIndexOp>(loc, receiverNode);
      Value sRank =
          rewriter.create<memref::LoadOp>(loc, nodeToRankMap, ValueRange{sIdx});
      Value rRank =
          rewriter.create<memref::LoadOp>(loc, nodeToRankMap, ValueRange{rIdx});
      Value isS = rewriter.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                 arith::CmpIPredicate::eq,
                                                 cluster.rank, sRank);
      auto ifOp = rewriter.create<scf::IfOp>(loc, TypeRange{}, isS, true);
      ifOp.getThenBodyBuilder(rewriter.getListener())
          .create<mpi::SendOp>(loc, retVal, sendView, tag.getResult(), rRank,
                               cluster.comm)
          ->setAttr("dhir.strided", rewriter.getUnitAttr());
      OpBuilder eb = ifOp.getElseBodyBuilder(rewriter.getListener());
      Value isR = eb.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                           arith::CmpIPredicate::eq,
                                           cluster.rank, rRank);
      auto rIf = eb.create<scf::IfOp>(loc, TypeRange{}, isR, true);
      rIf.getThenBodyBuilder(eb.getListener())
          .create<mpi::RecvOp>(loc, retVal, recvView, tag.getResult(), sRank,
                               cluster.comm)
          ->setAttr("dhir.strided", rewriter.getUnitAttr());
      (void)rIf.getElseBodyBuilder(eb.getListener());
    };

    // Pre-determine which neighbor pairs require ghost exchanges to avoid
    // emitting unnecessary barriers when no exchanges occur (e.g., at P=1).
    struct HaloPair {
      dhir::TaskOp rightTask, leftTask;
      int rightNode = 0;
      Value carried;
      int64_t partitionDim = 0, leftHaloRight = 0, rightHaloLeft = 0;
    };
    llvm::SmallVector<HaloPair> pairs;
    for (TaskOpInfo *rightInfo : level) {
      auto rightTask = dyn_cast<dhir::TaskOp>(rightInfo->op);
      if (!rightTask || !rightTask->hasAttr("stencil"))
        continue;
      std::optional<int> rightNode = nodeIndexOf(rightTask);
      if (!rightNode || *rightNode == 0)
        continue;
      auto rightRepId = rightTask->getAttrOfType<IntegerAttr>("repId");

      dhir::TaskOp leftTask;
      for (TaskOpInfo *ci : level) {
        auto c = dyn_cast<dhir::TaskOp>(ci->op);
        if (!c || !c->hasAttr("stencil") ||
            c->getAttrOfType<IntegerAttr>("repId") != rightRepId)
          continue;
        auto cn = nodeIndexOf(c);
        if (cn && *cn == *rightNode - 1) {
          leftTask = c;
          break;
        }
      }
      if (!leftTask)
        continue;

      if (transferPlan.isResidentLoop(originalLoop)) {
        for (const auto &right : transferPlan.inputHalos(rightTask)) {
          auto leftInputs = transferPlan.inputHalos(leftTask);
          auto left = llvm::find_if(leftInputs, [&](const auto &demand) {
            return demand.owned.base == right.owned.base;
          });
          if (left == leftInputs.end() || left->owned.axis != right.owned.axis)
            return rightTask.emitError(
                "inconsistent planned input halo across owners");
          if (left->right > 0 || right.left > 0)
            pairs.push_back({rightTask, leftTask, *rightNode, right.owned.base,
                             right.owned.axis, left->right, right.left});
        }
      } else {
        Value carried =
            mlir::dhir::stencilCarriedInput(rightTask, originalLoop);
        if (!carried)
          continue;
        HaloPair pair;
        pair.rightTask = rightTask;
        pair.leftTask = leftTask;
        pair.rightNode = *rightNode;
        pair.carried = carried;
        pair.partitionDim =
            rightTask->getAttrOfType<IntegerAttr>("stencilPartitionDim")
                .getInt();
        pair.leftHaloRight =
            leftTask->getAttrOfType<IntegerAttr>("haloRight").getInt();
        pair.rightHaloLeft =
            rightTask->getAttrOfType<IntegerAttr>("haloLeft").getInt();
        if (pair.leftHaloRight > 0 || pair.rightHaloLeft > 0)
          pairs.push_back(pair);
      }
    }
    if (pairs.empty())
      return success();

    rewriter.create<mpi::Barrier>(loc, retVal, cluster.comm);

    // Fallback materialization: gathers each rank's slab to the root and
    // broadcasts the full buffer when local chunk sizes are insufficient to
    // cover halo widths.
    auto materializeWholeBuffer = [&](Value baseBuffer, const HaloPair &pair) {
      Value rootIdx = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value rootRank = rewriter.create<memref::LoadOp>(loc, nodeToRankMap,
                                                       ValueRange{rootIdx});
      auto repId = pair.rightTask->getAttrOfType<IntegerAttr>("repId");
      for (TaskOpInfo *info : level) {
        auto owner = dyn_cast<dhir::TaskOp>(info->op);
        if (!owner || !owner->hasAttr("stencil") ||
            owner->getAttrOfType<IntegerAttr>("repId") != repId)
          continue;
        std::optional<int> ownerNode = nodeIndexOf(owner);
        if (!ownerNode || *ownerNode == 0)
          continue; // the root already holds its own slab
        auto range = taskRange(owner);
        Value chunk =
            rewriter.create<arith::SubIOp>(loc, range.second, range.first);
        Value slab = createAxisSubview(baseBuffer, pair.partitionDim,
                                       range.first, chunk);
        Value ownerIdx =
            rewriter.create<arith::ConstantIndexOp>(loc, *ownerNode);
        Value ownerRank = rewriter.create<memref::LoadOp>(loc, nodeToRankMap,
                                                          ValueRange{ownerIdx});
        Value isRoot = rewriter.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                      arith::CmpIPredicate::eq,
                                                      cluster.rank, rootRank);
        auto ifOp = rewriter.create<scf::IfOp>(loc, TypeRange{}, isRoot, true);
        ifOp.getThenBodyBuilder(rewriter.getListener())
            .create<mpi::RecvOp>(loc, retVal, slab, tag.getResult(), ownerRank,
                                 cluster.comm)
            ->setAttr("dhir.strided", rewriter.getUnitAttr());
        OpBuilder eb = ifOp.getElseBodyBuilder(rewriter.getListener());
        Value isOwner = eb.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                 arith::CmpIPredicate::eq,
                                                 cluster.rank, ownerRank);
        auto sendIf = eb.create<scf::IfOp>(loc, TypeRange{}, isOwner, true);
        sendIf.getThenBodyBuilder(eb.getListener())
            .create<mpi::SendOp>(loc, retVal, slab, tag.getResult(), rootRank,
                                 cluster.comm)
            ->setAttr("dhir.strided", rewriter.getUnitAttr());
        (void)sendIf.getElseBodyBuilder(eb.getListener());
      }
      llvm::SmallVector<Value> whole{baseBuffer};

      return broadcast(whole);
    };

    for (const HaloPair &pair : pairs) {
      Value baseBuffer = mapping.lookupOrDefault(pair.carried);
      auto lr = taskRange(pair.leftTask);
      auto rr = taskRange(pair.rightTask);
      Value leftChunk =
          rewriter.create<arith::SubIOp>(loc, lr.second, lr.first);
      Value rightChunk =
          rewriter.create<arith::SubIOp>(loc, rr.second, rr.first);

      // Verify that neighboring owner chunks are at least as large as the
      // requested halo. Narrow or degenerate chunks cannot provide full ghost
      // depth via nearest-neighbor exchanges alone; dynamically or statically
      // check chunk depth and fall back to full materialization if requirements
      // are not met.
      auto staticChunk = [&](std::pair<Value, Value> range,
                             dhir::TaskOp owner) -> std::optional<int64_t> {
        if (owner.getRangeOperands().size() == 2) {
          std::optional<int64_t> lo = getConstantIntValue(range.first);
          std::optional<int64_t> hi = getConstantIntValue(range.second);
          if (lo && hi)
            return *hi - *lo;
          return std::nullopt;
        }
        ArrayRef<int64_t> sr = owner.getOutRanges();
        if (sr.size() == 2)
          return sr[1] - sr[0];
        return std::nullopt;
      };
      std::optional<int64_t> leftStatic = staticChunk(lr, pair.leftTask);
      std::optional<int64_t> rightStatic = staticChunk(rr, pair.rightTask);

      Value haloOk;
      bool provenStatically = true;
      auto requireAtLeast = [&](Value chunk, std::optional<int64_t> known,
                                int64_t need) {
        if (need <= 0)
          return;
        if (known && *known >= need)
          return; // provable now; nothing to test at run time
        provenStatically = false;
        Value required = rewriter.create<arith::ConstantIndexOp>(loc, need);
        Value ok = rewriter.create<arith::CmpIOp>(loc, rewriter.getI1Type(),
                                                  arith::CmpIPredicate::uge,
                                                  chunk, required);
        haloOk =
            haloOk ? rewriter.create<arith::AndIOp>(loc, haloOk, ok).getResult()
                   : ok;
      };
      // Each owner must have sufficient local chunk depth to provide the
      // neighbor's halo.
      requireAtLeast(leftChunk, leftStatic, pair.rightHaloLeft);
      requireAtLeast(rightChunk, rightStatic, pair.leftHaloRight);

      // Emit point-to-point halo transfers once chunk sufficiency is verified.
      auto emitHaloExchange = [&]() {
        // Transfer left neighbor's upper boundary rows into right neighbor's
        // lower ghost region.
        if (pair.rightHaloLeft > 0) {
          Value width =
              rewriter.create<arith::ConstantIndexOp>(loc, pair.rightHaloLeft);
          Value start = rewriter.create<arith::SubIOp>(loc, lr.second, width);
          neighborTransfer(
              pair.rightNode - 1, pair.rightNode,
              createAxisSubview(baseBuffer, pair.partitionDim, start, width),
              createAxisSubview(baseBuffer, pair.partitionDim, start, width));
        }
        // Transfer right neighbor's lower boundary rows into left neighbor's
        // upper ghost region.
        if (pair.leftHaloRight > 0) {
          Value width =
              rewriter.create<arith::ConstantIndexOp>(loc, pair.leftHaloRight);
          Value start = rr.first;
          neighborTransfer(
              pair.rightNode, pair.rightNode - 1,
              createAxisSubview(baseBuffer, pair.partitionDim, start, width),
              createAxisSubview(baseBuffer, pair.partitionDim, start, width));
        }
      };

      if (provenStatically) {
        // Neighbor chunks statically satisfy halo depths; emit transfers
        // without runtime guards.
        emitHaloExchange();
        continue;
      }

      auto guard = rewriter.create<scf::IfOp>(loc, TypeRange{}, haloOk,
                                              /*withElseRegion=*/true);
      {
        OpBuilder::InsertionGuard ig(rewriter);
        rewriter.setInsertionPointToStart(guard.thenBlock());
        emitHaloExchange();
      }
      {
        OpBuilder::InsertionGuard ig(rewriter);
        rewriter.setInsertionPointToStart(guard.elseBlock());
        if (failed(materializeWholeBuffer(baseBuffer, pair)))
          return failure();
      }
    }
    rewriter.create<mpi::Barrier>(loc, retVal, cluster.comm);
    return success();
  };

  // Emit level `levelIdx` here. Its sync follows immediately unless the
  // level is slab-local across the rebuilt loop we are inside, in which
  // case the enclosing frame collects it and emits it once after the loop.
  auto emitLevelOrDefer = [&](size_t levelIdx,
                              bool allowDefer = true) -> LogicalResult {
    const std::vector<TaskOpInfo *> &level =
        dependencyGraph.tasksAt(dependencyGraph.levels[levelIdx]);
    // Exchange input ghost rows inline for resident-stencil loops.
    if (!deferFrames.empty() && deferFrames.back().resident)
      if (failed(emitStencilInputHalo(level, deferFrames.back().originalLoop)))
        return failure();
    if (failed(emitLevelBodies(level)))
      return failure();
    if (allowDefer && dependencyGraph.requireRefresh.empty() &&
        !deferFrames.empty() && canHoistLevelSync(level, deferFrames.back())) {
      deferFrames.back().levels.push_back(levelIdx);
      return success();
    }
    return emitLevelSync(level, /*hoistedOutOf=*/nullptr,
                         /*endpointOnly=*/nullptr,
                         /*deferredAfterLoop=*/nullptr,
                         /*forceBroadcastBases=*/nullptr,
                         /*allowEndpointDefer=*/allowDefer);
  };

  auto emitGuardedGroup = [&](const EmissionGroupPlan &plan) -> LogicalResult {
    SmallVector<std::pair<Value, Value>> mappedPairs;
    bool allMapped = true;
    for (auto [a, b] : plan.guardPairs) {
      Value ma = mapping.lookupOrNull(a);
      Value mb = mapping.lookupOrNull(b);
      if (!ma || !mb || !mlir::dhir::supportsRuntimeDisjointLayout(ma) ||
          !mlir::dhir::supportsRuntimeDisjointLayout(mb)) {
        allMapped = false;
        break;
      }
      mappedPairs.emplace_back(ma, mb);
    }
    llvm::DenseSet<Value> guardBases;
    for (auto [a, b] : plan.guardPairs) {
      guardBases.insert(a);
      guardBases.insert(b);
    }
    if (!allMapped) {
      for (size_t ci = 0; ci < plan.conservativeLevels.size(); ++ci) {
        auto consLvl = dependencyGraph.tasksAt(plan.conservativeLevels[ci]);
        const llvm::DenseSet<Value> *syncBases =
            (!deferFrames.empty() || ci + 1 < plan.conservativeLevels.size())
                ? &guardBases
                : nullptr;
        if (failed(emitLevelBodies(consLvl)) ||
            failed(emitLevelSync(consLvl, /*hoistedOutOf=*/nullptr,
                                 /*endpointOnly=*/nullptr,
                                 /*deferredAfterLoop=*/nullptr, syncBases,
                                 false)))
          return failure();
      }
      return success();
    }

    Value valid = RuntimeMemoryGuards::buildDisjointOrEmptyCondition(
        rewriter, loc, mappedPairs);
    auto slotType = MemRefType::get({1}, rewriter.getI32Type());
    Value local = rewriter.create<memref::AllocOp>(loc, slotType);
    Value agreed = rewriter.create<memref::AllocOp>(loc, slotType);
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value vote =
        rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), valid);
    rewriter.create<memref::StoreOp>(loc, vote, local, ValueRange{zero});
    rewriter.create<mpi::AllReduceOp>(loc, Type(), local, agreed,
                                      mpi::MPI_ReductionOpEnum::MPI_MIN,
                                      cluster.comm);
    Value decision =
        rewriter.create<memref::LoadOp>(loc, agreed, ValueRange{zero});
    rewriter.create<memref::DeallocOp>(loc, local);
    rewriter.create<memref::DeallocOp>(loc, agreed);
    Value safe = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, decision,
        rewriter.create<arith::ConstantIntOp>(loc, 0, 32));

    if (printOwnership || depGraphDebugEnabled())
      llvm::errs() << "[depGraph] emitted rank-agreed alias guard around "
                      "parallel emission group ("
                   << plan.optimisticLevels.size() << " opt / "
                   << plan.conservativeLevels.size() << " cons levels)\n";

    LogicalResult thenRes = success(), elseRes = success();
    auto branch = rewriter.create<scf::IfOp>(
        loc, safe,
        [&](OpBuilder &tb, Location tloc) {
          OpBuilder::InsertionGuard ig(rewriter);
          rewriter.setInsertionPointToEnd(tb.getInsertionBlock());
          for (size_t li : plan.optimisticLevels)
            if (failed(emitLevelOrDefer(li, /*allowDefer=*/false))) {
              thenRes = failure();
              break;
            }
          tb.create<scf::YieldOp>(tloc);
        },
        [&](OpBuilder &eb, Location eloc) {
          OpBuilder::InsertionGuard ig(rewriter);
          rewriter.setInsertionPointToEnd(eb.getInsertionBlock());
          for (size_t ci = 0; ci < plan.conservativeLevels.size(); ++ci) {
            auto consLvl = dependencyGraph.tasksAt(plan.conservativeLevels[ci]);
            const llvm::DenseSet<Value> *syncBases =
                (!deferFrames.empty() ||
                 ci + 1 < plan.conservativeLevels.size())
                    ? &guardBases
                    : nullptr;
            if (!deferFrames.empty() && deferFrames.back().resident &&
                failed(emitStencilInputHalo(consLvl,
                                            deferFrames.back().originalLoop))) {
              elseRes = failure();
              break;
            }
            if (failed(emitLevelBodies(consLvl)) ||
                failed(emitLevelSync(consLvl, /*hoistedOutOf=*/nullptr,
                                     /*endpointOnly=*/nullptr,
                                     /*deferredAfterLoop=*/nullptr, syncBases,
                                     /*allowEndpointDefer=*/false))) {
              elseRes = failure();
              break;
            }
          }
          eb.create<scf::YieldOp>(eloc);
        });
    branch->setAttr("dhir.rankAgreedGuard", rewriter.getUnitAttr());
    rewriter.setInsertionPointAfter(branch);
    return success(succeeded(thenRes) && succeeded(elseRes));
  };
  // Emit a block in program order. Setup operations are ordinary SSA
  // definitions, not a module-wide prologue: moving a pure definition
  // before preceding serial work can change the value seen by a task (and
  // can even violate dominance for values defined in nested control flow).
  //
  //   atax's converge body is
  //     replicate(tmp[i] += A[i][j]*x[j]) ; for j { y[j] += A[i][j]*tmp[i] }
  //   second loop depends on that prev replicate, so cant mess ordering
  //   atax failed due to this, fixed after fixing ordering
  //
  // Order also settles nesting depth: a replicate that was a
  // sibling of the converge loop is reached before the loop is entered,
  // so it is emitted once rather than once per iteration.
  std::function<LogicalResult(Block &)> emitBody =
      [&](Block &body) -> LogicalResult {
    for (Operation &bodyOp : body) {
      // Terminators are re-created by their own handlers
      // (scf.for/scf.if yields, scf.while conditions); cloning them
      // here would leave the rebuilt block with two terminators.
      if (mlir::isa<mlir::dhir::YieldOp>(bodyOp) ||
          mlir::isa<mlir::scf::YieldOp>(bodyOp) ||
          mlir::isa<mlir::scf::ConditionOp>(bodyOp))
        continue;

      if (mlir::isa<mlir::dhir::TaskOp>(bodyOp)) {
        // Tasks of one level are independent, so the whole level is
        // ready as a group at the position of its last task.
        auto it = taskToLevel.find(&bodyOp);
        if (it == taskToLevel.end() || levelEmitted[it->second])
          continue;

        if (levelTasksRemaining[it->second] == 0) {
          bodyOp.emitError("task scheduling level was visited more than once");
          return failure();
        }
        --levelTasksRemaining[it->second];

        // Topological levels can interleave in source order. For
        // example, A and C may be independent while B (between
        // them) depends on A, producing levels {A,C}, {B}. Mark
        // levels ready at their last source task, but release them
        // only in topological order so B cannot run first.
        while (nextLevelToEmit < dependencyGraph.levels.size() &&
               levelTasksRemaining[nextLevelToEmit] == 0) {
          auto git = levelToGuardedGroup.find(nextLevelToEmit);
          if (git != levelToGuardedGroup.end()) {
            const EmissionGroupPlan &plan =
                dependencyGraph.guardedGroups[git->second];
            bool allReady = true;
            for (size_t li : plan.optimisticLevels)
              if (levelTasksRemaining[li] != 0) {
                allReady = false;
                break;
              }
            if (!allReady)
              break;
            if (plan.optimisticLevels.front() != nextLevelToEmit ||
                plan.optimisticLevels.back() !=
                    nextLevelToEmit + plan.optimisticLevels.size() - 1) {
              bodyOp.emitError(
                  "guarded emission group levels are not contiguous");
              return failure();
            }
            for (size_t li : plan.optimisticLevels)
              levelEmitted[li] = true;
            if (failed(emitGuardedGroup(plan)))
              return failure();
            nextLevelToEmit += plan.optimisticLevels.size();
            continue;
          }
          levelEmitted[nextLevelToEmit] = true;
          if (failed(emitLevelOrDefer(nextLevelToEmit)))
            return failure();
          ++nextLevelToEmit;
        }
        continue;
      }

      if (auto forOp = mlir::dyn_cast<mlir::scf::ForOp>(bodyOp)) {
        bool wrapsTasks = false;
        forOp.walk([&](mlir::dhir::TaskOp) { wrapsTasks = true; });

        if (wrapsTasks) {

          Value lb = mapping.lookupOrDefault(forOp.getLowerBound());
          Value ub = mapping.lookupOrDefault(forOp.getUpperBound());
          Value step = mapping.lookupOrDefault(forOp.getStep());

          SmallVector<Value> initArgs;
          for (Value init : forOp.getInitArgs())
            initArgs.push_back(mapping.lookupOrDefault(init));
          // Levels emitted inside this loop may owe their sync to
          // the point after it. The frame collects them because
          // the loop op is not addressable until its builder
          // returns.
          deferFrames.emplace_back();
          deferFrames.back().originalLoop = forOp.getOperation();
          // Check if the loop qualifies as a resident-stencil
          // loop based on IR properties (stencil tasks operating
          // on loop-carried state).
          deferFrames.back().resident =
              transferPlan.isResidentLoop(forOp) ||
              mlir::dhir::isResidentStencilLoop(forOp.getOperation());
          // The region builder returns void, so a failure in the
          // recursion has to be carried out by hand; dropping it
          // left a half-built loop to fail obscurely later.
          LogicalResult bodyResult = success();
          auto newForOp = rewriter.create<mlir::scf::ForOp>(
              loc, lb, ub, step, initArgs,
              [&](OpBuilder &bodyBuilder, Location bodyLoc, Value newIV,
                  ValueRange newIterArgs) {
                deferFrames.back().newBody = bodyBuilder.getInsertionBlock();
                mapping.map(forOp.getInductionVar(), newIV);
                for (auto pair :
                     llvm::zip(forOp.getRegionIterArgs(), newIterArgs))
                  mapping.map(std::get<0>(pair), std::get<1>(pair));

                rewriter.setInsertionPointToEnd(
                    bodyBuilder.getInsertionBlock());
                if (failed(emitBody(*forOp.getBody()))) {
                  bodyResult = failure();
                  return;
                }

                auto oldYield =
                    cast<mlir::scf::YieldOp>(forOp.getBody()->getTerminator());
                SmallVector<Value> yieldValues;
                for (Value value : oldYield.getOperands())
                  yieldValues.push_back(mapping.lookupOrDefault(value));
                rewriter.setInsertionPointToEnd(
                    bodyBuilder.getInsertionBlock());
                rewriter.create<mlir::scf::YieldOp>(bodyLoc, yieldValues);
              },
              forOp.getUnsignedCmp());
          DeferFrame frame = deferFrames.pop_back_val();
          if (failed(bodyResult))
            return failure();
          for (auto pair : llvm::zip(forOp.getResults(), newForOp.getResults()))
            mapping.map(std::get<0>(pair), std::get<1>(pair));

          rewriter.setInsertionPointAfter(newForOp.getOperation());

          // Emit deferred level synchronizations after loop completion.
          // frame.originalLoop allows evaluating post-loop buffer references
          // to prune unnecessary broadcasts.
          //
          // frame.originalLoop is handed down so the broadcast
          // site can tell that it is emitting PAST a loop and ask
          // whether the buffer still has a reader there, rather
          // than reusing a decision taken at the producer's
          // in-loop position.
          {
            OpBuilder::InsertionGuard materializeGuard(rewriter);
            if (!frame.levels.empty()) {
              Value ran = rewriter.create<arith::CmpIOp>(
                  loc,
                  newForOp.getUnsignedCmp() ? arith::CmpIPredicate::ult
                                            : arith::CmpIPredicate::slt,
                  newForOp.getLowerBound(), newForOp.getUpperBound());
              auto guard =
                  rewriter.create<scf::IfOp>(loc, TypeRange{}, ran, false);
              rewriter.setInsertionPointToStart(guard.thenBlock());
            }
            for (size_t levelIdx : frame.levels)
              if (failed(emitLevelSync(
                      dependencyGraph.tasksAt(dependencyGraph.levels[levelIdx]),
                      frame.newBody, /*endpointOnly=*/nullptr,
                      frame.originalLoop)))
                return failure();
          }

          // Assemble observable outputs whose recurring in-loop transfers were
          // elided. Guarded by the loop trip condition to prevent assembling
          // unwritten buffers.
          if (!frame.endpointGathers.empty()) {
            Value ran = rewriter.create<arith::CmpIOp>(
                loc,
                newForOp.getUnsignedCmp() ? arith::CmpIPredicate::ult
                                          : arith::CmpIPredicate::slt,
                newForOp.getLowerBound(), newForOp.getUpperBound());
            auto ranIf = rewriter.create<mlir::scf::IfOp>(
                loc, mlir::TypeRange{}, ran, /*withElse=*/false);

            // Collect unique producer tasks for the endpoint gather pass.
            std::vector<TaskOpInfo *> endpointTasks;
            for (auto &pending : frame.endpointGathers)
              if (!llvm::is_contained(endpointTasks, pending.first))
                endpointTasks.push_back(pending.first);

            OpBuilder::InsertionGuard endpointGuard(rewriter);
            rewriter.setInsertionPointToStart(ranIf.thenBlock());
            if (failed(emitLevelSync(endpointTasks, frame.newBody,
                                     &frame.endpointGathers)))
              return failure();
          }
          continue;
        }
        // A loop with no tasks is redundant work that every rank
        // repeats; clone it where it stands.
      }

      if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(bodyOp)) {
        bool wrapsTasks = false;
        ifOp.walk([&](mlir::dhir::TaskOp) { wrapsTasks = true; });
        if (wrapsTasks) {
          Value condition = mapping.lookupOrDefault(ifOp.getCondition());
          bool hasElse = !ifOp.getElseRegion().empty();
          // A result-producing scf.if needs an else region to
          // reconstruct; without one the rebuilt op would fail
          // obscurely in the verifier — reject it clearly.
          if (!ifOp.getResultTypes().empty() && !hasElse) {
            ifOp.emitError("scf.if that wraps tasks produces results but has "
                           "no else region; unsupported");
            return failure();
          }
          auto newIfOp = rewriter.create<mlir::scf::IfOp>(
              loc, ifOp.getResultTypes(), condition, true, hasElse);

          auto rebuildBranch = [&](Block &oldBlock,
                                   Block &newBlock) -> LogicalResult {
            rewriter.setInsertionPointToStart(&newBlock);
            if (failed(emitBody(oldBlock)))
              return failure();
            auto oldYield = cast<mlir::scf::YieldOp>(oldBlock.getTerminator());
            SmallVector<Value> yieldValues;
            for (Value value : oldYield.getOperands())
              yieldValues.push_back(mapping.lookupOrDefault(value));
            if (auto existing = newBlock.empty() ? mlir::scf::YieldOp()
                                                 : dyn_cast<mlir::scf::YieldOp>(
                                                       &newBlock.back())) {
              existing->setOperands(yieldValues);
            } else {
              // Inspect back() safely: empty blocks have no terminator under
              // NDEBUG.
              rewriter.setInsertionPointToEnd(&newBlock);
              rewriter.create<mlir::scf::YieldOp>(loc, yieldValues);
            }
            return success();
          };

          if (failed(rebuildBranch(ifOp.getThenRegion().front(),
                                   newIfOp.getThenRegion().front())))
            return failure();
          if (hasElse && failed(rebuildBranch(ifOp.getElseRegion().front(),
                                              newIfOp.getElseRegion().front())))
            return failure();
          for (auto pair : llvm::zip(ifOp.getResults(), newIfOp.getResults()))
            mapping.map(std::get<0>(pair), std::get<1>(pair));
          rewriter.setInsertionPointAfter(newIfOp);
          continue;
        }
      }

      if (auto whileOp = mlir::dyn_cast<mlir::scf::WhileOp>(bodyOp)) {
        bool wrapsTasks = false;
        whileOp.walk([&](mlir::dhir::TaskOp) { wrapsTasks = true; });
        if (wrapsTasks) {
          SmallVector<Value> inits;
          for (Value init : whileOp.getInits())
            inits.push_back(mapping.lookupOrDefault(init));
          auto newWhileOp = rewriter.create<mlir::scf::WhileOp>(
              loc, whileOp.getResultTypes(), inits, ArrayRef<NamedAttribute>{});

          Block *newBefore = rewriter.createBlock(
              &newWhileOp.getBefore(), {},
              whileOp.getBeforeBody()->getArgumentTypes(),
              SmallVector<Location>(whileOp.getBeforeBody()->getNumArguments(),
                                    loc));
          Block *newAfter = rewriter.createBlock(
              &newWhileOp.getAfter(), {},
              whileOp.getAfterBody()->getArgumentTypes(),
              SmallVector<Location>(whileOp.getAfterBody()->getNumArguments(),
                                    loc));
          for (auto pair : llvm::zip(whileOp.getBeforeBody()->getArguments(),
                                     newBefore->getArguments()))
            mapping.map(std::get<0>(pair), std::get<1>(pair));
          for (auto pair : llvm::zip(whileOp.getAfterBody()->getArguments(),
                                     newAfter->getArguments()))
            mapping.map(std::get<0>(pair), std::get<1>(pair));

          rewriter.setInsertionPointToStart(newBefore);
          if (failed(emitBody(*whileOp.getBeforeBody())))
            return failure();
          auto oldCondition = whileOp.getConditionOp();
          SmallVector<Value> conditionArgs;
          for (Value value : oldCondition.getArgs())
            conditionArgs.push_back(mapping.lookupOrDefault(value));
          rewriter.setInsertionPointToEnd(newBefore);
          rewriter.create<mlir::scf::ConditionOp>(
              loc, mapping.lookupOrDefault(oldCondition.getCondition()),
              conditionArgs);

          rewriter.setInsertionPointToStart(newAfter);
          if (failed(emitBody(*whileOp.getAfterBody())))
            return failure();
          auto oldYield = whileOp.getYieldOp();
          SmallVector<Value> yieldValues;
          for (Value value : oldYield.getOperands())
            yieldValues.push_back(mapping.lookupOrDefault(value));
          rewriter.setInsertionPointToEnd(newAfter);
          rewriter.create<mlir::scf::YieldOp>(loc, yieldValues);

          for (auto pair :
               llvm::zip(whileOp.getResults(), newWhileOp.getResults()))
            mapping.map(std::get<0>(pair), std::get<1>(pair));
          rewriter.setInsertionPointAfter(newWhileOp);
          continue;
        }
      }

      // Fallback: an ordinary op with no tasks is cloned verbatim.
      // A task still inside means the dispatch above cannot rebuild
      // it (only scf.for/scf.if/scf.while are handled); fail with a
      // clear error at the offending op instead of cloning an
      // unconverted dhir.task.
      bool clonesTask = false;
      bodyOp.walk([&](mlir::dhir::TaskOp) { clonesTask = true; });
      if (clonesTask) {
        bodyOp.emitError(
            "task is wrapped in a construct the dhir-to-mpi rebuild "
            "cannot reconstruct; only scf.for/scf.if/scf.while may "
            "wrap tasks");
        return failure();
      }

      cloneAndMapResults(rewriter, bodyOp, mapping);
    }
    return success();
  };

  if (failed(emitBody(body)))
    return failure();
  if (nextLevelToEmit != dependencyGraph.levels.size()) {
    op.emitError("not all task scheduling levels were emitted");
    return failure();
  }

  return success();
}
