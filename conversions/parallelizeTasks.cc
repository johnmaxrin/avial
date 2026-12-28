#include "conversions/parallelizeTasks.h"

#include "analysis/localExecution.h"

#include "includes/dhirOps.h"

#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_PARALLELIZETASKSPASS
#include "dialect/Passes.h.inc"

namespace {

/// Keeps the outermost `numParallel` dimensions of `op` parallel and turns the
/// others into scf.for loops inside them.
static void splitParallelLoop(RewriterBase &rewriter, scf::ParallelOp op,
                              unsigned numParallel) {
  if (numParallel >= op.getNumLoops())
    return;
  Location loc = op.getLoc();
  rewriter.setInsertionPoint(op);
  auto outer = scf::ParallelOp::create(
      rewriter, loc, op.getLowerBound().take_front(numParallel),
      op.getUpperBound().take_front(numParallel),
      op.getStep().take_front(numParallel));
  rewriter.setInsertionPointToStart(outer.getBody());
  scf::LoopNest inner = scf::buildLoopNest(
      rewriter, loc, op.getLowerBound().drop_front(numParallel),
      op.getUpperBound().drop_front(numParallel),
      op.getStep().drop_front(numParallel));

  SmallVector<Value> ivs(outer.getInductionVars());
  for (scf::ForOp loop : inner.loops)
    ivs.push_back(loop.getInductionVar());
  rewriter.eraseOp(op.getBody()->getTerminator());
  rewriter.inlineBlockBefore(
      op.getBody(), inner.loops.back().getBody()->getTerminator(), ivs);
  rewriter.eraseOp(op);
}

struct ParallelizeTasksPass
    : impl::ParallelizeTasksPassBase<ParallelizeTasksPass> {
  using ParallelizeTasksPassBase::ParallelizeTasksPassBase;

  void runOnOperation() override {
    if (minWork < 0) {
      emitError(getOperation().getLoc())
          << "dhir-parallelize-tasks: min-work (task-parallel-min-work of the "
             "pipeline) must not be negative, but is "
          << static_cast<int64_t>(minWork);
      return signalPassFailure();
    }
    IRRewriter rewriter(&getContext());
    if (failed(adjustParallelLoops(rewriter)))
      return signalPassFailure();
    if (!parallelLoops)
      return;
    // Recollect after serializing loops. The conversion can replace a
    // surrounding body and invalidate handles into the old revision.
    SmallVector<linalg::LinalgOp> ops;
    // One in the body of another is left to linalg-to-loops.
    getOperation().walk<WalkOrder::PreOrder>([&](linalg::LinalgOp op) {
      if (op->getParentOfType<TaskOp>())
        ops.push_back(op);
      return WalkResult::skip();
    });

    for (linalg::LinalgOp op : ops) {
      auto task = op->getParentOfType<TaskOp>();
      auto plan = planLocalExecution(op, task, minWork, parallelLoops);
      if (plan.kind == LocalExecution::Serial)
        continue;

      rewriter.setInsertionPoint(op);
      // An ordered fold with no parallel iterator still needs a device
      // launch. Keep its entire recurrence in one thread, in source order.
      if (plan.kind == LocalExecution::Device && !plan.dimensions) {
        auto loc = op.getLoc();
        Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
        Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
        auto single = scf::ParallelOp::create(rewriter, loc, ValueRange{zero},
                                              ValueRange{one}, ValueRange{one});
        rewriter.moveOpBefore(op, single.getBody()->getTerminator());
        rewriter.setInsertionPoint(op);
      }
      FailureOr<linalg::LinalgLoops> loops =
          linalg::linalgOpToParallelLoops(rewriter, op);
      if (failed(loops)) {
        op.emitOpError("cannot be lowered to parallel loops");
        return signalPassFailure();
      }
      rewriter.eraseOp(op);
      if (plan.kind == LocalExecution::Device)
        continue;

      // Iterators (parallel, reduction, parallel) give an scf.parallel in an
      // scf.for in an scf.parallel. Keep only the outermost one parallel.
      scf::ParallelOp outermost;
      SmallVector<scf::ParallelOp> nested;
      for (Operation *loop : *loops)
        if (auto parallel = dyn_cast<scf::ParallelOp>(loop)) {
          if (parallel->getParentOfType<scf::ParallelOp>())
            nested.push_back(parallel);
          else
            outermost = parallel;
        }
      for (scf::ParallelOp parallel : llvm::reverse(nested))
        if (failed(applyHostBand(rewriter, parallel, 0)))
          return signalPassFailure();
      if (!outermost)
        continue;

      // Constants and index computations in the scalar region may disappear
      // or cost no work in the lowered band. Apply the checkpoint policy now
      // too, without widening the prefix proved for the structured payload.
      auto lowered =
          planLocalExecution(outermost, task, minWork, parallelLoops);
      if (failed(applyHostBand(rewriter, outermost,
                               std::min(plan.dimensions, lowered.dimensions))))
        return signalPassFailure();
    }
  }

private:
  static LogicalResult applyHostBand(RewriterBase &rewriter,
                                     scf::ParallelOp loop,
                                     unsigned dimensions) {
    if (dimensions) {
      splitParallelLoop(rewriter, loop, dimensions);
      return success();
    }
    rewriter.setInsertionPoint(loop);
    if (failed(scf::parallelForToNestedFors(rewriter, loop)))
      return loop.emitOpError("cannot be turned into sequential loops");
    return success();
  }

  /// Apply the same outer-band choice to existing task loops, including
  /// projected kernels and loops reloaded from a task checkpoint.
  LogicalResult adjustParallelLoops(RewriterBase &rewriter) {
    SmallVector<std::pair<scf::ParallelOp, unsigned>> changes;
    getOperation().walk<WalkOrder::PreOrder>([&](scf::ParallelOp loop) {
      auto task = loop->getParentOfType<TaskOp>();
      if (!task)
        return WalkResult::skip();
      // This walk only descends into a band selected for serialization.
      bool nested = bool(loop->getParentOfType<scf::ParallelOp>());
      auto plan =
          planLocalExecution(loop, task, minWork, parallelLoops && !nested);
      if (plan.kind == LocalExecution::Serial) {
        changes.emplace_back(loop, 0);
        // Each of its iterations would now start the threads of the loops
        // inside it, which do even less work.
        return WalkResult::advance();
      }
      if (plan.kind == LocalExecution::Workshare &&
          plan.dimensions < loop.getNumLoops())
        changes.emplace_back(loop, plan.dimensions);
      // The loops inside it start no threads of their own.
      return WalkResult::skip();
    });
    // The inner ones first: converting a loop may replace those inside it.
    for (auto [loop, dimensions] : llvm::reverse(changes))
      if (failed(applyHostBand(rewriter, loop, dimensions)))
        return failure();
    return success();
  }
};

} // namespace

} // namespace dhir
} // namespace mlir
