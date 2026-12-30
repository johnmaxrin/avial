#include "mlir/Transforms/DialectConversion.h"

#include "conversions/lowerReplicateOp.h"
#include "includes/dhirDialect.h"
#include "includes/dhirTypes.h"
#include "includes/clusterConfig.h"
#include "includes/taskBuilder.h"
#include "includes/workSplit.h"
#include "analysis/localExecution.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "analysis/arrayPartitionAnalysis.h"
#include "reductionLowering.h"

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include <optional>

using namespace mlir;

namespace {
struct LowerShard : public OpConversionPattern<mlir::dhir::ReplicateOp> {
  explicit LowerShard(MLIRContext *ctx) : OpConversionPattern(ctx, 2) {}

  LogicalResult
  matchAndRewrite(mlir::dhir::ReplicateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    if (getPartitionRecipe(op) != PartitionRecipe::Axes)
      return failure();
    if (!op->getParentOfType<mlir::dhir::ScheduleOp>())
      return op.emitError(
          "dhir.replicate lowered before being nested in dhir.schedule");
    auto prototype = TaskSpec::forReplicate(op, /*axisGroup=*/true);
    if (failed(prototype))
      return failure();
    auto devices = getTargetDevices(op);
    if (failed(devices))
      return failure();
    auto &deviceVec = *devices;
    auto loop = mlir::dhir::getReplicatedLoop(op);
    if (!loop || loop->step != 1)
      return op.emitError(
          "CPU sharding requires a signed unit-step index loop");
    Value partitionedIV = loop->iv;
    Operation *outerForOp = partitionedIV.getParentRegion()->getParentOp();
    if (outerForOp->getNumResults())
      return op.emitError("cannot partition a loop with iter_args");
    for (Operation &inner : op.getBody().front().without_terminator())
      if (&inner != outerForOp && (inner.getNumRegions() || !isPure(&inner)))
        return inner.emitOpError(
            "expected one loop and pure scalar setup in CPU replicate");
    bool dynamicBounds = !loop->hasConstantBounds();
    int64_t lb = getConstantIntValue(loop->lb).value_or(0);
    int64_t ub = getConstantIntValue(loop->ub).value_or(0);
    int64_t num_devices = deviceVec.size();
    if (num_devices == 0) {
      llvm::errs() << "Error: No target devices are configured\n";
      return failure();
    }
    if (!dynamicBounds && ub <= lb) {
      rewriter.eraseOp(op);
      return success();
    }
    if (!dynamicBounds && lb < 0)
      return op.emitError("negative CPU shard origin");
    SmallVector<int64_t> chunk_sizes;
    if (!dynamicBounds) {
      auto shares = computeCostBasedChunks(op, deviceVec, lb, ub);
      if (failed(shares))
        return failure();
      // Unlike direct rows, runtime collects one count from every node,
      // including zero-work owners skipped by computeCostBasedChunks.
      chunk_sizes.resize(num_devices);
      for (auto &share : *shares)
        chunk_sizes[share.deviceIndex] = share.end - share.start;
    }
    llvm::SmallVector<mlir::Value> insVec(op.getReads().begin(),
                                          op.getReads().end());
    llvm::SmallVector<mlir::Value> outsVec(op.getWrites().begin(),
                                           op.getWrites().end());

    auto payload = mlir::dhir::planAxisPayload(
        op, partitionedIV, llvm::any_of(deviceVec, deviceHasGpus));
    if (failed(payload))
      return failure();
    if (payload->stencilAxis >= 0)
      prototype->stencil = TaskSpec::Stencil{payload->stencilAxis,
                                             payload->left, payload->right};

    // Clone setup once, preserving SSA result numbers and the original
    // descriptor for queries such as memref.dim. No references to operations
    // in the old replicate may escape when the region is erased.
    IRMapping setup;
    SmallVector<Value> cuts;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);
      for (Operation &inner : op.getBody().front().without_terminator())
        if (&inner != outerForOp)
          rewriter.clone(inner, setup);
      if (dynamicBounds) {
        auto materialize = [&](OpFoldResult value) {
          return setup.lookupOrDefault(
              getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), value));
        };
        Value lower = materialize(loop->lb), upper = materialize(loop->ub);
        // Empty loops provide no evidence about the lower bound. Even an
        // empty subview must start inside its descriptor or at the end.
        if (getConstantIntValue(loop->lb) != 0) {
          Value runs = arith::CmpIOp::create(
              rewriter, op.getLoc(), arith::CmpIPredicate::slt, lower, upper);
          Value zero = arith::ConstantIndexOp::create(rewriter, op.getLoc(), 0);
          lower =
              arith::SelectOp::create(rewriter, op.getLoc(), runs, lower, zero);
          upper =
              arith::SelectOp::create(rewriter, op.getLoc(), runs, upper, zero);
        }
        auto result = emitPartitionCuts(rewriter, op, deviceVec, lower, upper,
                                        loop->step, loop->rounding);
        if (failed(result))
          return failure();
        cuts = std::move(*result);
      }
    }

    // Private accumulation buffers for outputs that are not row slabs: one
    // buffer per such output, shared by every shard task.  Each rank runs at
    // most one shard of a replicate, so one buffer per replicate is enough
    // and costs one output-sized allocation instead of num_devices of them.
    llvm::SmallVector<Value> privateOutBuffers(outsVec.size());
    if (payload->hasReduction) {
      OpBuilder::InsertionGuard privGuard(rewriter);
      rewriter.setInsertionPoint(op);
      for (size_t i = 0; i < outsVec.size(); ++i) {
        if (!payload->reductions[i])
          continue;
        auto ty = cast<MemRefType>(outsVec[i].getType());
        SmallVector<Value> dynSizes;
        for (unsigned d = 0; d < (unsigned)ty.getRank(); ++d)
          if (ty.isDynamicDim(d))
            dynSizes.push_back(rewriter.create<memref::DimOp>(
                op.getLoc(), outsVec[i], (int64_t)d));
        privateOutBuffers[i] =
            rewriter.create<memref::AllocOp>(op.getLoc(), ty, dynSizes);
      }
    }

    int64_t current = lb;
    for (int i = 0; i < num_devices; ++i) {
      int64_t chunk = 0;
      int64_t start = 0;
      int64_t end = 0;
      Value startVal;
      Value chunkVal;
      Value endVal;
      Value shardZeroVal;

      TaskSpec spec = *prototype;
      spec.device = deviceVec[i];
      spec.name = std::to_string(i);
      IRMapping mapping = setup;
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(op);

      if (dynamicBounds) {
        startVal = cuts[i];
        endVal = cuts[i + 1];
        chunkVal =
            rewriter.create<arith::SubIOp>(op.getLoc(), endVal, startVal);
        // Materialise the shard-local lower bound here, while the
        // insertion point is still in front of the task op.  A value
        // created afterwards would be referenced from inside the task
        // region without dominating it (the rebased shards begin at 0).
        shardZeroVal = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), 0);
      } else {
        chunk = chunk_sizes[i];
        start = current;
        end = start + chunk;
        current = end;
      }

      // Tracks whether any operand was replaced by a subview along the
      // partitioned dimension. If so the task body indexes the slice from
      // 0, so the loop must run over [0, chunk). If nothing was
      // subviewed the task still indexes the full array, so the loop must
      // run over the absolute range [start, end).
      llvm::DenseSet<Value> sliced;

      auto createPartitionSubview = [&](Value buffer,
                                        const auto &partitionInfo) -> Value {
        auto memrefType = dyn_cast<MemRefType>(buffer.getType());
        if (!memrefType || partitionInfo.partitionDimension < 0 ||
            partitionInfo.partitionDimension >= memrefType.getRank())
          return Value();

        SmallVector<OpFoldResult> offsets, sizes, strides;
        for (int64_t d = 0; d < memrefType.getRank(); ++d) {
          bool partitioned = d == partitionInfo.partitionDimension;
          // A trailing empty share may start one past the final element.
          // Keep its endpoint as SSA so static subview checks do not require
          // a dereferenceable offset for an empty domain.
          if (partitioned && dynamicBounds)
            offsets.push_back(startVal);
          else if (partitioned && !chunk)
            offsets.push_back(Value(
                rewriter.create<arith::ConstantIndexOp>(op.getLoc(), start)));
          else
            offsets.push_back(rewriter.getIndexAttr(partitioned ? start : 0));

          if (partitioned)
            sizes.push_back(dynamicBounds
                                ? OpFoldResult(chunkVal)
                                : OpFoldResult(rewriter.getIndexAttr(chunk)));
          else if (memrefType.isDynamicDim(d))
            sizes.push_back(OpFoldResult(
                rewriter.create<memref::DimOp>(op.getLoc(), buffer, d)));
          else
            sizes.push_back(
                OpFoldResult(rewriter.getIndexAttr(memrefType.getDimSize(d))));
          strides.push_back(rewriter.getIndexAttr(1));
        }

        return rewriter.create<memref::SubViewOp>(op.getLoc(), buffer, offsets,
                                                  sizes, strides);
      };

      for (int i = 0; i < (int)insVec.size(); ++i) {
        auto in = insVec[i];
        auto partitionInfo = payload->inputs[i];

        if (partitionInfo.strategy != partitionInfo.NO_PARTITION) {
          Value subview = createPartitionSubview(in, partitionInfo);
          if (!subview)
            return op.emitError("failed to create input partition subview");
          spec.reads.push_back(subview);
          mapping.map(in, subview);
          sliced.insert(in);
        } else {
          mapping.map(in, in);
          spec.reads.push_back(in);
        }
      }

      for (int i = 0; i < (int)outsVec.size(); ++i) {
        auto out = outsVec[i];
        auto partitionInfo = payload->outputs[i];

        if (payload->reductions[i]) {
          // Accumulate into this shard's private buffer.  The buffer
          // spans the whole output and the body keeps global indices,
          // so no rebasing is needed for it.
          spec.writes.push_back(privateOutBuffers[i]);
          mapping.map(out, privateOutBuffers[i]);
          spec.partials.push_back({i, *payload->reductions[i]});
          spec.outputPartitionDims.push_back(-1);
        } else if (partitionInfo.strategy != partitionInfo.NO_PARTITION) {
          Value subview = createPartitionSubview(out, partitionInfo);
          if (!subview) {
            op.emitError("failed to create output partition subview");
            return failure();
          }

          spec.writes.push_back(subview);
          mapping.map(out, subview);
          sliced.insert(out);
          spec.outputPartitionDims.push_back(partitionInfo.partitionDimension);
        } else {
          // Absolute indexing keeps the same proved transfer axis.
          spec.writes.push_back(out);
          mapping.map(out, out);
          spec.outputPartitionDims.push_back(partitionInfo.partitionDimension);
        }
      }

      if (dynamicBounds)
        spec.rangeOperands = {startVal, endVal};
      else {
        spec.outStart = start;
        spec.outEnd = end;
      }
      auto taskOr = createTaskShell(rewriter, op.getLoc(), spec);
      if (failed(taskOr))
        return failure();
      auto taskOp = *taskOr;
      rewriter.setInsertionPoint(taskOp.getRegion().front().getTerminator());

      // Seed shard 0 with the prior output; other shards start from the
      // combiner identity.
      for (auto [reduceIdx, kind] : spec.partials) {
        Value priv = privateOutBuffers[reduceIdx];
        if (i == 0)
          rewriter.create<memref::CopyOp>(op.getLoc(), outsVec[reduceIdx],
                                          priv);
        else
          mlir::dhir::fillReductionIdentity(rewriter, op.getLoc(), priv, kind);
      }
      //   rebased  -> [0,chunk)
      //   otherwise -> [start,end), global
      // The second case covers any replicate who uses NO_PARTITION.
      // The runtime path keeps the identical two cases, with the bounds
      // expressed as SSA values so the shard still iterates exactly its
      // own slice of the (runtime sized) iteration space.
      bool indicesRebased = !sliced.empty();
      const int64_t loopLb = indicesRebased ? 0 : start;
      const int64_t loopUb = indicesRebased ? chunk : end;
      Value dynamicLoopLb;
      Value dynamicLoopUb;
      if (dynamicBounds) {
        if (indicesRebased) {
          // Both bounds must already dominate the task region; the
          // zero was created above, before the task op.
          dynamicLoopLb = shardZeroVal;
          dynamicLoopUb = chunkVal;
        } else {
          dynamicLoopLb = startVal;
          dynamicLoopUb = endVal;
        }
      }

      // Apply the checked uses to the first clone, before moving the body
      // into scf.parallel. Whole buffers keep their global coordinates.
      auto rebaseWholeBuffers = [&] {
        if (!indicesRebased)
          return;
        OpBuilder::InsertionGuard guard(rewriter);
        for (const auto &use : *payload->translations) {
          if (sliced.contains(use.buffer))
            continue;
          Operation *access = mapping.lookup(use.op);
          auto shiftMap = [&](auto op) {
            AffineMap map = op.getAffineMap();
            SmallVector<AffineExpr> results(map.getResults());
            results[use.axis] = results[use.axis] + start;
            rewriter.modifyOpInPlace(op, [&] {
              op.setMap(AffineMap::get(map.getNumDims(), map.getNumSymbols(),
                                       results, op.getContext()));
            });
          };
          if (!dynamicBounds) {
            if (auto load = dyn_cast<affine::AffineLoadOp>(access)) {
              shiftMap(load);
              continue;
            }
            if (auto store = dyn_cast<affine::AffineStoreOp>(access)) {
              shiftMap(store);
              continue;
            }
          }
          rewriter.setInsertionPoint(access);
          Value offset = dynamicBounds
                             ? startVal
                             : Value(rewriter.create<arith::ConstantIndexOp>(
                                   access->getLoc(), start));
          Value global = rewriter.create<arith::AddIOp>(
              access->getLoc(), access->getOperand(use.operand), offset);
          rewriter.modifyOpInPlace(
              access, [&] { access->setOperand(use.operand, global); });
        }
      };

      for (auto &innerOp : op.getRegion().front().without_terminator()) {
        if (&innerOp != outerForOp)
          continue;
        auto cloned = rewriter.clone(innerOp, mapping);
        rebaseWholeBuffers();

        // -- scf.for --
        if (auto clonedScfFor = mlir::dyn_cast<mlir::scf::ForOp>(cloned)) {
          // A runtime trip count is expected on the dynamic path:
          // the shard's bounds are supplied explicitly below.
          if (!dynamicBounds &&
              (!mlir::getConstantIntValue(clonedScfFor.getUpperBound()) ||
               !mlir::getConstantIntValue(clonedScfFor.getLowerBound()))) {
            llvm::errs() << "Error: Not a constant loop bound!\n";
            return failure();
          }
          // Emit fresh independent constants for loop bounds,
          // otherwise overwriting causes bugs
          // Eg: operand (a [1, N) loop with step 1 shares the value),
          // overwriting it in place would silently rewrite the step also
          // (on the dynamic path the bounds are re-used SSA values).
          //
          // These constants must be emitted *before* the cloned loop.
          // Because clonedScfFor already sits at the insertion point,
          // newly created constants would otherwise be inserted after it.
          // While harmless when replacing the loop with scf.parallel,
          // the partialReduce path retains clonedScfFor and updates its
          // operands, causing an SSA dominance violation where operands
          // do not dominate their use (e.g. constant-trip `A[0] += B[i]`).
          Value lbVal;
          Value ubVal;
          {
            OpBuilder::InsertionGuard boundGuard(rewriter);
            rewriter.setInsertionPoint(clonedScfFor);
            lbVal = dynamicBounds ? dynamicLoopLb
                                  : rewriter.create<arith::ConstantIndexOp>(
                                        clonedScfFor.getLoc(), loopLb);
            ubVal = dynamicBounds ? dynamicLoopUb
                                  : rewriter.create<arith::ConstantIndexOp>(
                                        clonedScfFor.getLoc(), loopUb);
          }

          // A scatter output (partialReduce) is updated through a
          // data-dependent index via plain load/modify/store, so
          // concurrent iterations would lose updates.  The shard is
          // already the unit of MPI parallelism; keep its own loop
          // serial rather than emitting a racy scf.parallel.
          if (payload->hasReduction) {
            clonedScfFor.getLowerBoundMutable().assign(lbVal);
            clonedScfFor.getUpperBoundMutable().assign(ubVal);
            continue;
          }

          auto parallelOp = rewriter.create<scf::ParallelOp>(
              clonedScfFor.getLoc(), ValueRange{lbVal}, ValueRange{ubVal},
              ValueRange{clonedScfFor.getStep()}, ValueRange{});

          rewriter.setInsertionPointToStart(parallelOp.getBody());
          mapping.map(clonedScfFor.getInductionVar(),
                      parallelOp.getInductionVars()[0]);

          for (auto &bodyOp : clonedScfFor.getBody()->without_terminator())
            rewriter.clone(bodyOp, mapping);

          rewriter.eraseOp(clonedScfFor);
        }
        // ── affine.for ───────────────────────────────────────────────
        else if (auto clonedAffineFor =
                     mlir::dyn_cast<mlir::affine::AffineForOp>(cloned)) {
          // Applied the exact same [loopLb, loopUb) logic to the
          // affine.for lowering path by updating its AffineMaps
          clonedAffineFor.setLowerBoundMap(
              AffineMap::getConstantMap(loopLb, rewriter.getContext()));
          clonedAffineFor.setUpperBoundMap(
              AffineMap::getConstantMap(loopUb, rewriter.getContext()));

          // Build an scf.parallel with the same trip count so downstream
          // lowering can parallelise it the same way as the scf.for path.
          Value lbVal = rewriter.create<arith::ConstantIndexOp>(
              clonedAffineFor.getLoc(), loopLb);
          Value ubVal = rewriter.create<arith::ConstantIndexOp>(
              clonedAffineFor.getLoc(), loopUb);
          Value stepVal = rewriter.create<arith::ConstantIndexOp>(
              clonedAffineFor.getLoc(), clonedAffineFor.getStepAsInt());

          // Same scatter race as the scf.for path above: keep the
          // shard's loop serial when an output is updated through a
          // data-dependent index.
          if (payload->hasReduction) {
            continue;
          }

          auto parallelOp = rewriter.create<scf::ParallelOp>(
              clonedAffineFor.getLoc(), ValueRange{lbVal}, ValueRange{ubVal},
              ValueRange{stepVal}, ValueRange{});

          rewriter.setInsertionPointToStart(parallelOp.getBody());
          mapping.map(clonedAffineFor.getInductionVar(),
                      parallelOp.getInductionVars()[0]);

          for (auto &bodyOp : clonedAffineFor.getBody()->without_terminator())
            rewriter.clone(bodyOp, mapping);

          rewriter.eraseOp(clonedAffineFor);
        }
      }
    }

    rewriter.setInsertionPoint(op);
    for (auto value : privateOutBuffers)
      if (value)
        rewriter.create<memref::DeallocOp>(op.getLoc(), value);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace
void mlir::dhir::addShardLowering(RewritePatternSet &patterns) {
  patterns.add<LowerShard>(patterns.getContext());
}
