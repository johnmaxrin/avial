#include "conversions/parallelizeTasks.h"

#include "analysis/opCost.h"

#include "includes/dhirOps.h"
#include "includes/clusterConfig.h"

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

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_PARALLELIZETASKSPASS
#include "dialect/Passes.h.inc"

namespace {

/// Enough iterations to share out evenly between the threads of a node.
constexpr int64_t kMaxParallelIterations = 256;

static bool onGpuNode(TaskOp task) {
  auto target = task->getAttrOfType<TargetDeviceSpecAttr>("target");
  return target && deviceHasGpus(target);
}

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
    SmallVector<linalg::LinalgOp> ops;
    // One in the body of another is left to linalg-to-loops.
    getOperation().walk<WalkOrder::PreOrder>([&](linalg::LinalgOp op) {
      if (op->getParentOfType<TaskOp>())
        ops.push_back(op);
      return WalkResult::skip();
    });

    IRRewriter rewriter(&getContext());
    if (failed(makeSmallLoopsSequential(rewriter)))
      return signalPassFailure();
    if (!parallelLoops)
      return;
    for (linalg::LinalgOp op : ops) {
      bool onGpu = onGpuNode(op->getParentOfType<TaskOp>());

      // The loops around the first parallel iterator are sequential, so each of
      // their iterations starts the threads again: what counts is the work
      // inside them. The scf.parallel spans the parallel iterators that follow.
      SmallVector<int64_t> ranges = op.getStaticLoopRanges();
      SmallVector<utils::IteratorType> iterators = op.getIteratorTypesArray();
      size_t first = llvm::find(iterators, utils::IteratorType::parallel) -
                     iterators.begin();
      int64_t work =
          getWork(ArrayRef(ranges).drop_front(first), getBodyCost(op));
      // Left to linalg-to-loops.
      if (!onGpu && work < minWork)
        continue;

      rewriter.setInsertionPoint(op);
      FailureOr<linalg::LinalgLoops> loops =
          linalg::linalgOpToParallelLoops(rewriter, op);
      if (failed(loops)) {
        op.emitOpError("cannot be lowered to parallel loops");
        return signalPassFailure();
      }
      rewriter.eraseOp(op);
      if (onGpu)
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
      for (scf::ParallelOp parallel : nested) {
        rewriter.setInsertionPoint(parallel);
        if (failed(scf::parallelForToNestedFors(rewriter, parallel))) {
          parallel.emitOpError("cannot be turned into sequential loops");
          return signalPassFailure();
        }
      }
      if (!outermost)
        continue;

      // OpenMP collapses the parallel dimensions into one loop, which computes
      // the indices of every iteration anew and is not vectorized. So take only
      // as many dimensions as give enough iterations to share out, each worth
      // about half of min-work: the least that is worth a thread.
      int64_t wanted = std::min(kMaxParallelIterations,
                                work / std::max<int64_t>(minWork / 2, 1));
      unsigned numParallel = 0;
      for (int64_t iterations = 1;
           numParallel < outermost.getNumLoops() && iterations < wanted;
           ++numParallel)
        iterations = getWork(ranges[first + numParallel], iterations);
      splitParallelLoop(rewriter, outermost, std::max(numParallel, 1u));
    }
  }

private:
  /// The parallel loops that the tasks have already, such as those
  /// dhir-lower-replicate makes.
  LogicalResult makeSmallLoopsSequential(RewriterBase &rewriter) {
    SmallVector<scf::ParallelOp> small;
    getOperation().walk<WalkOrder::PreOrder>([&](scf::ParallelOp loop) {
      auto task = loop->getParentOfType<TaskOp>();
      if (!task || onGpuNode(task) ||
          (parallelLoops && task->hasAttr("shardGroup")))
        return WalkResult::skip();
      auto around = loop->getParentOfType<scf::ParallelOp>();
      bool inSmall = around && llvm::is_contained(small, around);
      if (loop.getNumReductions() == 0 &&
          (inSmall || !parallelLoops || getLoopWork(loop) < minWork)) {
        small.push_back(loop);
        // Each of its iterations would now start the threads of the loops
        // inside it, which do even less work.
        return WalkResult::advance();
      }
      // The loops inside it start no threads of their own.
      return WalkResult::skip();
    });
    // The inner ones first: converting a loop may replace those inside it.
    for (scf::ParallelOp loop : llvm::reverse(small)) {
      rewriter.setInsertionPoint(loop);
      if (failed(scf::parallelForToNestedFors(rewriter, loop)))
        return loop.emitOpError("cannot be turned into sequential loops");
    }
    return success();
  }
};

} // namespace

} // namespace dhir
} // namespace mlir
