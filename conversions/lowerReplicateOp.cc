#include "conversions/lowerReplicateOp.h"

#include "analysis/accessProof.h"
#include "conversions/entryGuard.h"
#include "analysis/shardPartition.h"
#include "analysis/arrayPartitionAnalysis.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/taskBuilder.h"
#include "includes/workSplit.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#include <functional>
#include <set>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_LOWERREPLICATEOPPASS
#include "dialect/Passes.h.inc"

namespace {

static Operation *findOuterLoop(Block &body) {
  for (Operation &inner : body.without_terminator())
    if (isa<scf::ForOp, affine::AffineForOp>(inner))
      return &inner;
  return nullptr;
}

// Static rows need full storage coverage. Dynamic rows are clamped to the
// descriptor and usesOnlyRow is required for each sliced output below.
static LogicalResult
checkReplicatedLoop(mlir::dhir::ReplicateOp op,
                    const mlir::dhir::ReplicatedLoop &loop,
                    std::optional<std::pair<int64_t, int64_t>> rows,
                    SmallVectorImpl<mlir::dhir::BufferAccess> &accesses) {
  Operation *loopOp = mlir::dhir::getLoopOf(loop.iv);
  for (Operation &other : op.getRegion().front())
    if (&other != loopOp && isa<scf::ForOp, affine::AffineForOp>(other))
      return other.emitError("dhir.replicate: the body has more than one loop");
  if (loopOp->getNumResults() != 0)
    return loopOp->emitError(
        "dhir.replicate: loops with iter_args are not supported");

  if (Operation *unknown = mlir::dhir::collectBufferAccesses(op, accesses))
    return unknown->emitOpError(
        "in a dhir.replicate: cannot tell which buffers it reads and writes, "
        "so the other nodes might not receive its results");
  for (const mlir::dhir::BufferAccess &access : accesses) {
    if (!access.isWrite)
      continue;
    if (!llvm::is_contained(op.getWrites(), access.memref))
      return access.op->emitOpError(
          "in a dhir.replicate writes a buffer that is not one of its "
          "'writes', so the other nodes would not receive it");
    if (!access.usesRow(loop.iv))
      return access.op->emitOpError(
          "in a dhir.replicate writes a buffer whose first subscript is not "
          "the index of the replicated loop alone, so the rows each node "
          "sends would not be those it wrote");
    if (!rows)
      continue;
    auto [firstRow, lastRow] = *rows;
    if (!coversPartitionInterval(loop.iv, access.memref, 0))
      return access.op->emitOpError(
                 "in a dhir.replicate writes a buffer that may not have a row "
                 "for every iteration of the replicated loop (")
             << firstRow << " to " << lastRow
             << "), so the nodes would send memory outside it";
    for (const BufferAccess &other : accesses)
      if (other.memref == access.memref && !other.isWrite &&
          !independentOfRowWrites(loop, other))
        return other.op->emitOpError(
            "in a dhir.replicate possibly accesses an element that another "
            "iteration "
            "of the replicated loop writes; its iterations must be "
            "independent");
  }
  return success();
}

// A node executes [start, end) with the source loop's step. The final
// endpoint follows the last executed iteration by exactly one row.
struct NodeShare {
  OpFoldResult start, end;
  mlir::TargetDeviceSpecAttr device;
  int deviceIndex;
};

// The rows of `buffer` that the iterations [start, end) of a loop pick, as far
// as the buffer has them, and the first of them. A loop may run past the end of
// a buffer (or start before it) under a condition that keeps its body off the
// buffer there.
static std::pair<Value, Value>
makeRowsAtRunTime(OpBuilder &b, Location loc, Value buffer,
                  const NodeShare &share,
                  DenseMap<std::pair<Value, Value>, Value> &cuts) {
  auto type = cast<MemRefType>(buffer.getType());
  // Share the actual clamped endpoint between adjacent views. Carry
  // monotonicity through the SSA graph even for non-adjacent owners.
  auto cut = [&](OpFoldResult row, Value previous) -> Value {
    Value v = getValueOrCreateConstantIndexOp(b, loc, row);
    Value &result = cuts[{buffer, v}];
    if (!result) {
      if (!previous)
        previous = arith::ConstantIndexOp::create(b, loc, 0);
      Value rows = memref::DimOp::create(b, loc, buffer, 0);
      Value limit = arith::MinSIOp::create(b, loc, v, rows);
      result = arith::MaxSIOp::create(b, loc, previous, limit);
    }
    return result;
  };
  Value first = cut(share.start, {});
  Value count = arith::SubIOp::create(b, loc, cut(share.end, first), first);

  SmallVector<OpFoldResult> offsets(type.getRank(), b.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(type.getRank(), b.getIndexAttr(1));
  SmallVector<OpFoldResult> sizes = memref::getMixedSizes(b, loc, buffer);
  offsets[0] = first;
  sizes[0] = count;
  return {b.create<memref::SubViewOp>(loc, buffer, offsets, sizes, strides),
          first};
}

struct ConvertReplicateOp : public OpConversionPattern<ReplicateOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::dhir::ReplicateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->hasAttr("dhir.cpu_shard"))
      return failure();
    if (!op->getParentOfType<mlir::dhir::ScheduleOp>())
      return op.emitError(
          "dhir.replicate lowered before being nested in dhir.schedule");

    auto devicesOr = getTargetDevices(op);
    if (failed(devicesOr))
      return failure();

    Block &body = op.getRegion().front();
    Operation *outerLoop = findOuterLoop(body);
    if (!outerLoop)
      return op.emitError("dhir.replicate body has no scf.for/affine.for");

    std::optional<mlir::dhir::ReplicatedLoop> loop =
        mlir::dhir::getReplicatedLoop(op);
    if (!loop)
      return outerLoop->emitError(
          "dhir.replicate: the loop's step must be a constant, and its bounds "
          "constants or the index values of an scf.for");
    for (OpFoldResult bound : {loop->lb, loop->ub})
      if (auto value = dyn_cast<Value>(bound);
          value && !mlir::dhir::definedOutsideScope(value, op))
        return outerLoop->emitError("dhir.replicate: the loop's bounds must be "
                                    "known before the dhir.replicate");

    // The first and the last row, if the bounds are constant.
    std::optional<std::pair<int64_t, int64_t>> rows;
    llvm::SmallVector<NodeShare> shares;
    Location loc = op.getLoc();
    if (loop->hasConstantBounds()) {
      int64_t lb = *getConstantIntValue(loop->lb);
      auto chunksOr = computeCostBasedChunks(
          op, *devicesOr, lb, *getConstantIntValue(loop->ub), loop->step);
      if (failed(chunksOr))
        return failure();
      rows = {lb, chunksOr->back().end - 1};
      for (const DeviceChunk &c : *chunksOr)
        shares.push_back({rewriter.getIndexAttr(c.start),
                          rewriter.getIndexAttr(c.end), c.device,
                          c.deviceIndex});
    } else if (loop->step <= 0) {
      return op.emitError("cannot partition a loop whose step is not positive");
    }
    llvm::SmallVector<mlir::dhir::BufferAccess> accesses;
    if (failed(checkReplicatedLoop(op, *loop, rows, accesses)))
      return failure();

    llvm::SmallVector<mlir::Value> insVec(op.getReads().begin(),
                                          op.getReads().end());
    llvm::SmallVector<mlir::Value> outsVec(op.getWrites().begin(),
                                           op.getWrites().end());

    // A task's operand is the node's rows of a buffer if the body uses the
    // buffer only to load and store the row the loop's index picks, and
    // otherwise the whole buffer, as for an input that may not have all of
    // these rows. The body keeps the loop's own indices, except in the first
    // subscript of the former. Rows that are only known at run time are limited
    // to those the buffer has.
    bool hasAffineAccess =
        op.getRegion()
            .walk([](Operation *access) {
              return isa<affine::AffineLoadOp, affine::AffineStoreOp>(access)
                         ? WalkResult::interrupt()
                         : WalkResult::advance();
            })
            .wasInterrupted();
    // Only the subscripts of a memref.load or memref.store are changed below.
    auto usesOnlyOwnRow = [&](Value memref) {
      return !hasAffineAccess && mlir::dhir::usesOnlyRow(op, memref, loop->iv);
    };
    llvm::DenseSet<Value> sliced;
    for (Value memref : insVec)
      if (usesOnlyOwnRow(memref) &&
          (!rows || coversPartitionInterval(loop->iv, memref, 0)))
        sliced.insert(memref);
    for (Value memref : outsVec) {
      if (usesOnlyOwnRow(memref))
        sliced.insert(memref);
      else if (memref.getDefiningOp<memref::SubViewOp>())
        // dhir-to-mpi would take the subview for the rows a task wrote.
        return op.emitError("dhir.replicate: cannot split a loop that writes a "
                            "memref.subview and uses other rows of it than "
                            "the ones its index picks");
      else if (!rows && hasAffineAccess)
        return op.emitError("dhir.replicate: cannot split a loop whose bounds "
                            "are not constant before its affine loads and "
                            "stores are lowered (lower-affine)");
      else if (!rows)
        // The task's outRanges could not say which rows it wrote.
        return op.emitError("dhir.replicate: cannot split a loop whose bounds "
                            "are not constant and that uses other rows of a "
                            "buffer it writes than the ones its index picks");
    }

    // Becomes the tasks' repId, which dhir.task verifies the same way.
    // checkReplicateIds has given every replicate an ID.
    Attribute id = op->getAttr("replicateID");
    if (!id || !getSignlessIntValue(id))
      return op.emitError()
             << "needs a signless integer or index 'replicateID', not " << id;
    auto repIdAttr = cast<IntegerAttr>(id);

    rewriter.setInsertionPoint(op);
    if (!rows) {
      Value lb = getValueOrCreateConstantIndexOp(rewriter, loc, loop->lb);
      Value ub = getValueOrCreateConstantIndexOp(rewriter, loc, loop->ub);
      auto cuts = emitPartitionCuts(rewriter, op, *devicesOr, lb, ub,
                                    loop->step, loop->rounding);
      if (failed(cuts))
        return failure();
      for (auto [i, device] : llvm::enumerate(*devicesOr))
        shares.push_back(
            {(*cuts)[i], (*cuts)[i + 1], device, static_cast<int>(i)});
    }

    // Only explicit requests are a visibility floor. The schedule planner
    // sees the actual slices, captures and serial readers after lowering.
    SmallVector<OutputDelivery> delivery(outsVec.size(),
                                         op->hasAttr("forceBroadcast")
                                             ? OutputDelivery::EveryNode
                                             : OutputDelivery::NodeZero);
    DenseMap<std::pair<Value, Value>, Value> cuts;
    for (const NodeShare &share : shares) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);

      IRMapping mapping;
      TaskSpec spec;
      spec.device = share.device;
      if (rows) {
        spec.outStart = *getConstantIntValue(share.start);
        spec.outEnd = *getConstantIntValue(share.end);
      } else {
        // outRanges cannot name the rows. Every output is a slice of just the
        // rows to send.
        spec.partitioned = false;
      }
      spec.repId = repIdAttr;
      spec.delivery = delivery;
      spec.name = std::to_string(share.deviceIndex);

      // The slices, as the body names them, and the row each starts at.
      llvm::DenseMap<Value, OpFoldResult> slices;
      auto addOperands = [&](ArrayRef<Value> buffers,
                             SmallVectorImpl<Value> &operands) {
        for (Value buffer : buffers) {
          Value operand = buffer;
          if (sliced.contains(buffer) && rows) {
            FailureOr<Value> slice =
                makeSliceAlongDim(rewriter, loc, buffer, 0, spec.outStart,
                                  spec.outEnd - spec.outStart);
            if (failed(slice))
              return failure();
            operand = *slice;
            slices[operand] = share.start;
          } else if (sliced.contains(buffer)) {
            Value first;
            std::tie(operand, first) =
                makeRowsAtRunTime(rewriter, loc, buffer, share, cuts);
            slices[operand] = first;
          }
          mapping.map(buffer, operand);
          operands.push_back(operand);
        }
        return success();
      };
      if (failed(addOperands(insVec, spec.reads)) ||
          failed(addOperands(outsVec, spec.writes)))
        return failure();
      spec.bases = outsVec;

      auto task = createTaskShell(rewriter, loc, spec);
      rewriter.setInsertionPoint(task.getRegion().front().getTerminator());

      for (Operation &inner : body.without_terminator()) {
        if (!isa<scf::ForOp, affine::AffineForOp>(inner)) {
          rewriter.clone(inner, mapping);
          continue;
        }

        Value stepV;
        Block *loopBody;
        if (auto f = dyn_cast<scf::ForOp>(inner)) {
          stepV = mapping.lookupOrDefault(f.getStep());
          loopBody = f.getBody();
        } else {
          auto a = cast<affine::AffineForOp>(inner);
          stepV =
              rewriter.create<arith::ConstantIndexOp>(loc, a.getStepAsInt());
          loopBody = a.getBody();
        }
        Value lbV = getValueOrCreateConstantIndexOp(rewriter, loc, share.start);
        Value ubV = getValueOrCreateConstantIndexOp(rewriter, loc, share.end);

        auto par = rewriter.create<scf::ParallelOp>(
            loc, ValueRange{lbV}, ValueRange{ubV}, ValueRange{stepV},
            ValueRange{});
        if (!deviceHasGpus(share.device))
          par->setAttr("dhir.local_cpu_region", rewriter.getUnitAttr());
        {
          OpBuilder::InsertionGuard g(rewriter);
          rewriter.setInsertionPointToStart(par.getBody());
          Value index = par.getInductionVars()[0];
          mapping.map(loop->iv, index);
          for (Operation &b : loopBody->without_terminator())
            rewriter.clone(b, mapping);

          // The slices of a share that starts at row 0 start there as well.
          if (slices.empty() || isConstantIntValue(share.start, 0))
            continue;
          rewriter.setInsertionPointToStart(par.getBody());
          // The row of a slice, by the row the slice starts at.
          llvm::DenseMap<Value, Value> rowFrom;
          auto rowIn = [&](Value slice) {
            OpFoldResult start = slices.lookup(slice);
            Value first = start == share.start ? lbV : cast<Value>(start);
            Value &row = rowFrom[first];
            if (!row)
              row = rewriter.create<arith::SubIOp>(loc, index, first);
            return row;
          };
          par.getBody()->walk([&](Operation *access) {
            if (auto load = dyn_cast<memref::LoadOp>(access)) {
              if (slices.contains(load.getMemRef()))
                load.getIndicesMutable()[0].set(rowIn(load.getMemRef()));
            } else if (auto store = dyn_cast<memref::StoreOp>(access)) {
              if (slices.contains(store.getMemRef()))
                store.getIndicesMutable()[0].set(rowIn(store.getMemRef()));
            }
          });
        }
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

// Takes the memref.dims of the buffers outside `op` out of it: its tasks may
// name only a slice of them, whose size is another one.
static void hoistSizes(mlir::dhir::ReplicateOp op) {
  SmallVector<memref::DimOp> dims;
  op.getRegion().walk([&](memref::DimOp dim) {
    if (mlir::dhir::isSizeFromOutside(dim, op))
      dims.push_back(dim);
  });
  for (memref::DimOp dim : dims) {
    if (std::optional<int64_t> index = dim.getConstantIndex()) {
      OpBuilder builder(op);
      dim.getIndexMutable().assign(
          builder.create<arith::ConstantIndexOp>(dim.getLoc(), *index));
    }
    dim->moveBefore(op);
  }
}

// Takes the computation of the replicated loop's bounds, unless they are
// constant, out of `op`, whose tasks each need their own part of the range. A
// bound of an affine.for is lowered to ops in front of the loop.
static void hoistBounds(mlir::dhir::ReplicateOp op) {
  std::optional<mlir::dhir::ReplicatedLoop> loop =
      mlir::dhir::getReplicatedLoop(op);
  if (!loop)
    return;
  std::function<void(Value)> hoist = [&](Value value) {
    Operation *def = value.getDefiningOp();
    if (!def || mlir::dhir::definedOutsideScope(value, op) ||
        def->getNumRegions() != 0 || !isMemoryEffectFree(def))
      return;
    for (Value operand : def->getOperands())
      hoist(operand);
    if (llvm::all_of(def->getOperands(), [&](Value operand) {
          return mlir::dhir::definedOutsideScope(operand, op);
        }))
      def->moveBefore(op);
  };
  for (OpFoldResult bound : {loop->lb, loop->ub})
    if (auto value = dyn_cast<Value>(bound))
      hoist(value);
}

// Takes the buffers that the body of `op` does not write off its `writes`: a
// node would send rows of them that it may not even have received.
static void dropUnwrittenOutputs(mlir::dhir::ReplicateOp op) {
  SmallVector<mlir::dhir::BufferAccess> accesses;
  if (mlir::dhir::collectBufferAccesses(op, accesses))
    return; // checkReplicatedLoop reports it.
  SmallVector<Value> reads(op.getReads()), writes;
  for (Value out : op.getWrites()) {
    bool written = false, read = false;
    for (const mlir::dhir::BufferAccess &access : accesses)
      if (access.memref == out)
        (access.isWrite ? written : read) = true;
    if (written)
      writes.push_back(out);
    else if (read && !llvm::is_contained(reads, out))
      reads.push_back(out);
  }
  if (writes.size() == op.getWrites().size())
    return;
  op.getReadsMutable().assign(reads);
  op.getWritesMutable().assign(writes);
}

// Gives each dhir.replicate without a replicateID a new one, and rejects one
// that repeats an ID of its schedule: the tasks of both would be taken for
// those of one replicate, which run in parallel.
static LogicalResult checkReplicateIds(ModuleOp module) {
  int64_t nextId = nextRepId(module);
  module.walk([&](mlir::dhir::ReplicateOp op) {
    if (!op->hasAttr("replicateID"))
      op->setAttr("replicateID",
                  Builder(op.getContext()).getI64IntegerAttr(nextId++));
  });

  WalkResult result = module.walk([&](mlir::dhir::ScheduleOp schedule) {
    std::set<int64_t> used;
    schedule.walk([&](mlir::dhir::TaskOp task) {
      if (auto id = getSignlessIntValue(task->getAttr("repId")))
        used.insert(*id);
    });
    return schedule.walk([&](mlir::dhir::ReplicateOp op) {
      auto id = getSignlessIntValue(op->getAttr("replicateID"));
      if (!id || used.insert(*id).second)
        return WalkResult::advance();
      op.emitError("repeats the replicateID ")
          << *id << " of another dhir.replicate or dhir.task in its schedule";
      return WalkResult::interrupt();
    });
  });
  return failure(result.wasInterrupted());
}

struct LowerReplicateOpPass
    : public mlir::dhir::impl::LowerReplicateOpPassBase<LowerReplicateOpPass> {
  using LowerReplicateOpPassBase::LowerReplicateOpPassBase;

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();
    ModuleOp module = getOperation();

    // ConvertReplicateOp splits each dhir.replicate over the cluster's devices.
    // Check for them once here, rather than have each replicate fail to
    // legalize.
    bool hasReplicate =
        module.walk([](dhir::ReplicateOp) { return WalkResult::interrupt(); })
            .wasInterrupted();
    if (hasReplicate && failed(getTargetDevices(module)))
      return signalPassFailure();

    if (failed(checkReplicateIds(module)))
      return signalPassFailure();
    module.walk([](dhir::ReplicateOp op) {
      hoistSizes(op);
      hoistBounds(op);
      dropUnwrittenOutputs(op);
    });

    // Hand-written schedules can bypass source selection. Preserve an
    // ordered fallback while the original captured loops still exist.
    if (hasReplicate && getTargetDevices(module)->size() > 1)
      for (ScheduleOp schedule : module.getOps<ScheduleOp>())
        if (!schedule.getBody().front().getOps<ReplicateOp>().empty())
          guardArgumentAliases(schedule, /*requireLayoutGuard=*/false);

    ConversionTarget target(getContext());

    target.addLegalDialect<mlir::arith::ArithDialect>();
    target.addLegalDialect<mlir::scf::SCFDialect>();
    target.addLegalDialect<mlir::affine::AffineDialect>();
    target.addLegalOp<mlir::dhir::TaskOp>();
    target.addIllegalOp<dhir::ReplicateOp>();
    target.addLegalOp<mlir::dhir::YieldOp>();
    target.addLegalDialect<mlir::memref::MemRefDialect>();
    target.addLegalDialect<mlir::math::MathDialect>();

    RewritePatternSet patterns(context);
    addShardLowering(patterns, localHistogram, profitability,
                     printDistribution);
    patterns.add<ConvertReplicateOp>(context);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
