#include "conversions/shardSchedule.h"
#include "analysis/ownershipPlan.h"
#include "analysis/shardRegion.h"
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
// A slab always covers the full cross-section on the other axes. Output
// assembly, halo exchange and the narrow-owner fallback share this projection.
static Value axisSlab(OpBuilder &b, Location loc, Value buffer, int64_t axis,
                      OpFoldResult start, OpFoldResult size) {
  auto type = cast<MemRefType>(buffer.getType());
  SmallVector<OpFoldResult> offsets, sizes, strides;
  for (int64_t d = 0; d < type.getRank(); ++d) {
    offsets.push_back(d == axis ? start : OpFoldResult(b.getIndexAttr(0)));
    if (d == axis)
      sizes.push_back(size);
    else if (type.isDynamicDim(d))
      sizes.push_back(b.create<memref::DimOp>(loc, buffer, d).getResult());
    else
      sizes.push_back(b.getIndexAttr(type.getDimSize(d)));
    strides.push_back(b.getIndexAttr(1));
  }
  return b.create<memref::SubViewOp>(loc, buffer, offsets, sizes, strides);
}

// The subview uses the same global coordinates on both ranks. Every rank
// visits these blocking handshakes in the same order.
static void transferSlab(OpBuilder &b, Location loc,
                         const ClusterValues &cluster, Value tag,
                         unsigned source, unsigned destination, Value slab) {
  auto retVal = mpi::RetvalType::get(b.getContext());
  auto rank = [&](unsigned node) {
    Value index = b.create<arith::ConstantIndexOp>(loc, node);
    return b.create<memref::LoadOp>(loc, cluster.nodeToRank, ValueRange{index})
        .getResult();
  };
  Value sender = rank(source), receiver = rank(destination);
  auto isSender = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                          cluster.rank, sender);
  auto ifOp = b.create<scf::IfOp>(loc, TypeRange{}, isSender, true);
  ifOp.getThenBodyBuilder(b.getListener())
      .create<mpi::SendOp>(loc, retVal, slab, tag, receiver, cluster.comm)
      ->setAttr("dhir.strided", b.getUnitAttr());
  OpBuilder eb = ifOp.getElseBodyBuilder(b.getListener());
  auto isReceiver = eb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                             cluster.rank, receiver);
  auto recv = eb.create<scf::IfOp>(loc, TypeRange{}, isReceiver, false);
  recv.getThenBodyBuilder(eb.getListener())
      .create<mpi::RecvOp>(loc, retVal, slab, tag, sender, cluster.comm)
      ->setAttr("dhir.strided", b.getUnitAttr());
}

// Check before accessing the slab. The first use of a carried field may be
// its input exchange, before the first execution of the writer in this loop.
static void checkEndpoints(OpBuilder &b, Location loc, Value buffer,
                           int64_t axis, Value first, Value last) {
  auto type = cast<MemRefType>(buffer.getType());
  if (!type.isDynamicDim(axis) && getConstantIntValue(first) &&
      getConstantIntValue(last))
    return; // Already checked by getShardRegion for the owner of this field.
  Value extent = b.create<memref::DimOp>(loc, buffer, axis);
  Value ordered =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, first, last);
  Value fits =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, last, extent);
  Value empty =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, first, last);
  Value nonnegative =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, first,
                              b.create<arith::ConstantIndexOp>(loc, 0));
  Value valid = b.create<arith::AndIOp>(
      loc, b.create<arith::AndIOp>(loc, nonnegative, ordered),
      b.create<arith::OrIOp>(loc, empty, fits));
  b.create<cf::AssertOp>(loc, valid, "invalid CPU shard endpoints");
}

static Value mappedIndex(ConversionPatternRewriter &b, IRMapping &mapping,
                         OpFoldResult endpoint) {
  if (auto v = dyn_cast<Value>(endpoint))
    return mapping.lookupOrNull(v);
  return materializeOpFoldResult(endpoint, b);
}

// Use one depth guard per field. If any sender is too narrow to cover its
// neighbor's demand, assemble and refresh the entire field once. A clamped
// transfer would miss rows beyond the immediate neighbor (including when it
// owns no rows at all).
static LogicalResult emitInputExchange(ConversionPatternRewriter &b,
                                       Location loc,
                                       const ClusterValues &cluster,
                                       IRMapping &mapping,
                                       const InputHaloExchange &exchange) {
  Value field = mapping.lookupOrNull(exchange.base);
  if (!field)
    return emitError(loc, "unmapped stencil field");
  SmallVector<Value> starts, ends, sizes;
  Value wide;
  for (auto [node, owner] : llvm::enumerate(exchange.owners)) {
    Value start = mappedIndex(b, mapping, owner.start);
    Value end = mappedIndex(b, mapping, owner.end);
    if (!start || !end)
      return emitError(loc, "unmapped stencil endpoints");
    checkEndpoints(b, loc, field, exchange.axis, start, end);
    Value size = b.create<arith::SubIOp>(loc, end, start);
    starts.push_back(start);
    ends.push_back(end);
    sizes.push_back(size);
    int64_t need = node ? exchange.owners[node - 1].right : 0;
    if (node + 1 < exchange.owners.size())
      need = std::max(need, exchange.owners[node + 1].left);
    auto lo = getConstantIntValue(owner.start),
         hi = getConstantIntValue(owner.end);
    if (!need || (lo && hi && __int128(*hi) - *lo >= need))
      continue;
    Value enough =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, size,
                                b.create<arith::ConstantIndexOp>(loc, need));
    wide =
        wide ? b.create<arith::AndIOp>(loc, wide, enough).getResult() : enough;
  }
  Value tag = b.create<arith::ConstantIntOp>(loc, 0, 32);
  auto send = [&](unsigned from, unsigned to, Value start, Value width) {
    transferSlab(b, loc, cluster, tag, from, to,
                 axisSlab(b, loc, field, exchange.axis, start, width));
  };
  auto exchangeFaces = [&] {
    for (unsigned node = 1; node < exchange.owners.size(); ++node) {
      if (int64_t left = exchange.owners[node].left) {
        Value width = b.create<arith::ConstantIndexOp>(loc, left);
        Value start = b.create<arith::SubIOp>(loc, ends[node - 1], width);
        send(node - 1, node, start, width);
      }
      if (int64_t right = exchange.owners[node - 1].right)
        send(node, node - 1, starts[node],
             b.create<arith::ConstantIndexOp>(loc, right));
    }
  };
  if (!wide) {
    exchangeFaces();
    return success();
  }
  auto guard = b.create<scf::IfOp>(loc, TypeRange{}, wide, true);
  OpBuilder::InsertionGuard insertion(b);
  b.setInsertionPointToStart(guard.thenBlock());
  exchangeFaces();
  b.setInsertionPointToStart(guard.elseBlock());
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  for (unsigned node = 1; node < exchange.owners.size(); ++node) {
    // Preserve the matching zero-count handshake at a valid offset.
    Value empty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                          sizes[node], zero);
    Value start = b.create<arith::SelectOp>(loc, empty, zero, starts[node]);
    send(node, 0, start, sizes[node]);
  }
  return emitRegionExchange(b, loc, cluster,
                            {TaskOutputRegion{field, 0, true}});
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
// writes that node's shard fills it.
struct AllgathervEntry {
  llvm::SmallVector<mlir::Value> startByNode;
  llvm::SmallVector<mlir::Value> sizeByNode;
  llvm::SmallVector<TaskOp> owners;
};

LogicalResult
mlir::dhir::emitShardSchedule(ScheduleOp op, const ScheduleStage &stage,
                              ScheduleObservations &observations,
                              ConversionPatternRewriter &rewriter,
                              IRMapping &mapping, const ClusterValues &cluster,
                              Value rankNode, bool printOwnership) {
  auto loc = op.getLoc();
  auto retVal = mpi::RetvalType::get(rewriter.getContext());
  Value nodeToRankMap = cluster.nodeToRank;
  int numNodes = cluster.numNodes;
  DenseMap<Attribute, int> deviceToIndex;
  for (auto [i, d] : llvm::enumerate(
           cluster.module->getAttrOfType<ArrayAttr>("dhir.target_devices")))
    deviceToIndex[d] = i;
  Block &body = *stage.ops.front()->getBlock();
  // Dataflow folding may insert constants at the start of the entry block.
  // Preserve the range by its surrounding operations, not a snapshot of
  // members that would lose these new SSA definitions.
  Operation *before = stage.ops.front()->getPrevNode();
  Operation *after = stage.ops.back()->getNextNode();
  DependencyGraph dependencyGraph;
  if (failed(dependencyGraph.planShards(op, stage, observations)))
    return failure();
  dependencyGraph.printDiGraph();
  // Validate reduction descriptors once before mutation; reject malformed or
  // inconsistent kinds.
  using ReductionKinds =
      SmallVector<std::optional<mlir::dhir::IntegerReductionKind>>;
  llvm::DenseMap<Operation *, ReductionKinds> reductionPlan;
  // Re-derive the logical regions on checkpoint reload before cloning any
  // task. Neither allocation identity nor the written operand alone tells
  // us where a relative interval starts.
  ShardRegions regions;
  ShardAccesses accesses;
  const TaskOpInfo *previous = nullptr;
  for (const auto &task : dependencyGraph.tasks) {
    for (unsigned i = 0; i < task.writes.size(); ++i) {
      auto region = getShardRegion(cast<TaskOp>(task.op), i);
      if (failed(region))
        return failure();
      regions[task.op].push_back(*region);
    }
    if (failed(verifyShardWriters(cast<TaskOp>(task.op), regions[task.op],
                                 &accesses[task.op])))
      return failure();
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
  auto transferPlan = OwnershipTransferPlan::build(
      dependencyGraph, op, observations, regions, accesses, printOwnership);
  if (failed(transferPlan))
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

      for (unsigned index = 0; index < task->writes.size(); ++index)
        if (!transferPlan->lookup(task->op, index).canDefer)
          return false;

      // The sync must land after the very loop the legality walk
      // inspected. Levels are released in topological order, which
      // can be a different place than where the task sits.
      if (mlir::dhir::nearestEnclosingSerialLoop(task->op) !=
          frame.originalLoop)
        return false;

      for (Value rangeOperand : taskOp.getRangeOperands())
        if (!isInvariantAcrossLoop(rangeOperand, frame.originalLoop) ||
            !canRematerialize(mapping.lookupOrDefault(rangeOperand),
                              frame.newBody))
          return false;

      for (const ShardRegion &region : regions[task->op]) {
        Value buffer = mapping.lookupOrNull(region.logical);
        if (!buffer || definedInsideBlock(buffer, frame.newBody))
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
        if (!isInvariantAcrossLoop(rangeOperand, frame.originalLoop) ||
            !canRematerialize(mapping.lookupOrDefault(rangeOperand),
                              frame.newBody))
          feasible = false;

      Value buffer =
          mapping.lookupOrNull(regions[task->op][writeIndex].logical);
      if (!buffer || definedInsideBlock(buffer, frame.newBody))
        feasible = false;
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
      [&](const std::vector<TaskOpInfo *> &level) -> LogicalResult {
    // The final endpoint can bound an earlier shard's IV only after every
    // ordered cut in this group is checked. Validate the entire level first.
    for (auto task : level) {
      auto taskOp = cast<TaskOp>(task->op);
      if (!deviceToIndex.count(taskOp.getTarget()))
        return taskOp.emitError(
            "task target device not found in dhir.target_devices");
      for (const auto &region : regions[task->op]) {
        if (region.axis < 0)
          continue;
        auto type = cast<MemRefType>(region.logical.getType());
        if (taskOp.getRangeOperands().empty() && !type.isDynamicDim(region.axis))
          continue;
        Value first = mappedIndex(rewriter, mapping, region.start);
        Value last = mappedIndex(rewriter, mapping, region.end);
        Value base = mapping.lookupOrNull(region.logical);
        if (!first || !last || !base)
          return taskOp.emitError("unmapped CPU shard interval");
        checkEndpoints(rewriter, loc, base, region.axis, first, last);
      }
    }
    for (auto task : level) {
      auto taskOp = cast<TaskOp>(task->op);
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
  // The barrier, gather and broadcast of one level.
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
      for (auto task : level) {
        auto taskOp = dyn_cast<mlir::dhir::TaskOp>(task->op);
        if (!taskOp)
          continue;
        auto nodeOpt = getTaskNodeIndex(taskOp);
        if (!nodeOpt || *nodeOpt < 0 || *nodeOpt >= numNodes)
          continue;
        int nodeIdx = *nodeOpt;
        for (auto [wi, region] : llvm::enumerate(regions[task->op])) {
          Value base = mapping.lookupOrDefault(region.logical);
          auto disq = [&] { disqualified.insert(base); };
          auto bt = cast<MemRefType>(base.getType());
          if (region.axis != 0 || !bt.getLayout().isIdentity() ||
              bt.getRank() < 1 || bt.getRank() > 3) {
            disq();
            continue;
          }
          const auto &planned = transferPlan->lookup(task->op, wi);
          auto own = planned.ownership;
          bool wantBcast = planned.broadcast;
          if (own.kind == mlir::dhir::OwnershipKind::RetainOwnedShard ||
              !wantBcast) {
            disq();
            continue;
          }
          AllgathervEntry &e = cand[base];
          if (e.owners.empty()) {
            e.startByNode.resize(numNodes);
            e.sizeByNode.resize(numNodes);
            e.owners.resize(numNodes);
          }
          if (e.owners[nodeIdx])
            disq();
          e.owners[nodeIdx] = taskOp;
        }
      }
      for (auto &kv : cand) {
        if (disqualified.contains(kv.first))
          continue;
        // Prove a dense prefix in logical node order. The runtime also
        // checks dynamic products and MPI count/displacement limits.
        OpFoldResult end = rewriter.getIndexAttr(0);
        bool dense = true;
        for (TaskOp owner : kv.second.owners) {
          if (!owner) {
            dense = false;
            break;
          }
          const auto &r = regions[owner].front();
          if (!equalIndexExpressions(end, r.start).isProven()) {
            dense = false;
            break;
          }
          end = r.end;
        }
        if (!dense)
          continue;
        auto type = cast<MemRefType>(kv.first.getType());
        if (auto last = getConstantIntValue(end)) {
          int64_t count = *last;
          for (int64_t d = 1; d < type.getRank(); ++d) {
            if (type.isDynamicDim(d))
              break;
            if (llvm::MulOverflow(count, type.getDimSize(d), count) ||
                count > INT_MAX) {
              dense = false;
              break;
            }
          }
        }
        if (dense)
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
        const auto &planned = transferPlan->lookup(task->op, writeIndex);
        bool forceAliasSync = !planned.refreshReason.empty() ||
                              (forceBroadcastBases &&
                               forceBroadcastBases->contains(origWriteBase));

        auto trace = [&](StringRef action) {
          if (!printOwnership)
            return;
          llvm::errs() << "[transfer] group=" << task->emissionGroup
                       << " version=" << task->repId << " out=" << writeIndex
                       << " guards=" << planned.guardDepth << " proposed="
                       << ownershipKindName(planned.ownership.kind)
                       << " hint=" << taskOp->hasAttr("dhir.refreshHint")
                       << " reason=";
          if (forceBroadcastBases &&
              forceBroadcastBases->contains(origWriteBase))
            llvm::errs() << "strict-alias";
          else if (!planned.refreshReason.empty())
            llvm::errs() << planned.refreshReason;
          else
            llvm::errs() << planned.ownership.reason;
          llvm::errs() << " placement=" << (hoistedOutOf ? "exit" : "inline")
                       << " action=" << action << "\n";
        };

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

          trace(forceAliasSync || planned.broadcast ? "reduce-refresh"
                                                    : "reduce");
          if (forceAliasSync || planned.broadcast) {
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
          ownership = planned.ownership;
          if (printOwnership)
            llvm::errs() << "[ownership] repId=" << task->repId << " out#"
                         << writeIndex << " -> "
                         << mlir::dhir::ownershipKindName(ownership.kind)
                         << " (" << ownership.reason << ")\n";

          if (planned.elide && !forceAliasSync) {
            trace("retain");
            continue; // Private, or a later matching writer owes the gather.
          }

          if (!forceAliasSync &&
              ownership.kind == mlir::dhir::OwnershipKind::RetainOwnedShard) {
            if (planned.privateStorage) {
              trace("retain");
              // A private intermediate: every rank already
              // holds exactly the slab its same-owner
              // consumer reads, and nothing outside can see
              // the final version.  Skip gather and
              // broadcast, as before.
              continue;
            }
            if (!hoistedOutOf && allowEndpointDefer &&
                deferEndpointGather(task, writeIndex)) {
              trace("defer");
              continue;
            }
            // Already past the loop, or the gather cannot be
            // moved out of it: assemble in place.
          }
        }
        const ShardRegion &region = regions[task->op][writeIndex];
        Value sourceBuffer = syncValue(region.logical);
        if (!sourceBuffer)
          return taskOp.emitOpError("cannot rematerialize logical output");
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
        int64_t partitionDim = region.axis;
        if (partitionDim < 0 || partitionDim >= sourceRank) {
          taskOp.emitError("invalid output partition dimension for gather");
          return failure();
        }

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
            trace("allgather");
            continue;
          }
        }

        if (sourceRank < 1 || sourceRank > 3) {
          llvm::errs() << "[Error] Unsupported Memref rank\n";
          return failure();
        }
        // Immediate slices already apply the origin. Deferred gathers and
        // absolute-index bodies need a fresh projection in this block.
        if (targetNodeIdx != 0) {
          Value slab = region.sliced() && !hoistedOutOf
                           ? buffer
                           : axisSlab(rewriter, loc, sourceBuffer, partitionDim,
                                      rangeStart, rangeSize);
          transferSlab(rewriter, loc, cluster, tag, targetNodeIdx, 0, slab);
        }

        // Deferred versions have a distinct post-loop reader set. Only
        // the conservative arm of a graph vote adds a path-specific demand.
        bool wantBroadcast =
            !endpointOnly &&
            (forceAliasSync || (deferredAfterLoop ? planned.terminalBroadcast
                                                  : planned.broadcast));
        trace(wantBroadcast ? "refresh" : "gather");
        if (wantBroadcast)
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

  // Emit level `levelIdx` here. Its sync follows immediately unless the
  // level is slab-local across the rebuilt loop we are inside, in which
  // case the enclosing frame collects it and emits it once after the loop.
  auto emitLevelOrDefer = [&](size_t levelIdx,
                              bool allowDefer = true) -> LogicalResult {
    const std::vector<TaskOpInfo *> &level =
        dependencyGraph.tasksAt(dependencyGraph.levels[levelIdx]);
    // Each planned exchange has exactly one trigger in this level.
    {
      bool emitted = false;
      for (TaskOpInfo *task : level)
        for (const auto &action : transferPlan->inputHalos(task->op)) {
          if (!emitted)
            rewriter.create<mpi::Barrier>(loc, retVal, cluster.comm);
          emitted = true;
          if (failed(emitInputExchange(rewriter, loc, cluster, mapping, action)))
            return failure();
        }
      if (emitted)
        rewriter.create<mpi::Barrier>(loc, retVal, cluster.comm);
    }
    if (failed(emitLevelBodies(level)))
      return failure();
    if (allowDefer && !deferFrames.empty() &&
        canHoistLevelSync(level, deferFrames.back())) {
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

    SmallVector<Value> buffers;
    for (auto [a, b] : mappedPairs)
      buffers.append({a, b});
    Value safe = AllDisjointOp::create(rewriter, loc, rewriter.getI1Type(),
                                       buffers);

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
  Block *entry = &body;
  std::function<LogicalResult(Block &)> emitBody =
      [&](Block &body) -> LogicalResult {
    for (Operation &bodyOp : body) {
      if (entry == &body) {
        if (&bodyOp == after)
          break;
        if (before && !before->isBeforeInBlock(&bodyOp))
          continue;
      }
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
