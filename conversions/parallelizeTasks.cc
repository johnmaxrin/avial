#include "conversions/parallelizeTasks.h"

#include "includes/dhirOps.h"
#include "includes/utils.h"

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

#include <limits>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_PARALLELIZETASKSPASS
#include "dialect/Passes.h.inc"

namespace {

/// Enough iterations to share out evenly between the threads of a node.
constexpr int64_t kMaxParallelIterations = 256;

/// An amount of work; dynamic shapes and loops in a body count as kLarge.
constexpr int64_t kLarge = std::numeric_limits<int64_t>::max();

static bool onGpuNode(TaskOp task) {
  auto target = task->getAttrOfType<TargetDeviceSpecAttr>("target");
  return target && deviceHasGpus(target);
}

/// What one iteration of the op costs: one for each op of its body, the
/// terminator included, which stands for the store, and more for a math
/// function, which is a call to libm or a long instruction sequence. The loads
/// of the operands are not counted.
static int64_t getBodyCost(linalg::LinalgOp op) {
  constexpr int64_t kMathFunctionCost = 16;
  int64_t cost = 0;
  WalkResult loops = op.getBlock()->walk([&](Operation *nested) {
    if (isa<LoopLikeOpInterface>(nested))
      return WalkResult::interrupt();
    if (isa<math::AbsFOp, math::AbsIOp, math::CopySignOp, math::FmaOp>(nested))
      cost += 1;
    else if (isa_and_nonnull<math::MathDialect>(nested->getDialect()))
      cost += kMathFunctionCost;
    else
      cost += 1;
    return WalkResult::advance();
  });
  return loops.wasInterrupted() ? kLarge : cost;
}

/// `cost` times the trip counts, or kLarge if one is dynamic.
static int64_t getWork(ArrayRef<int64_t> tripCounts, int64_t cost) {
  for (int64_t trips : tripCounts)
    if (ShapedType::isDynamic(trips) || llvm::MulOverflow(cost, trips, cost))
      return kLarge;
  return cost;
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
    SmallVector<linalg::LinalgOp> ops;
    getOperation().walk([&](linalg::LinalgOp op) {
      if (op->getParentOfType<TaskOp>())
        ops.push_back(op);
    });

    IRRewriter rewriter(&getContext());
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
};

} // namespace

} // namespace dhir
} // namespace mlir
