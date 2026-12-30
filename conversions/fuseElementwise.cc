#include "conversions/fuseElementwise.h"

#include "analysis/kernelPlacement.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_FUSEELEMENTWISEPASS
#include "dialect/Passes.h.inc"

namespace {

/// Whether the body of `op` only computes: another op, such as the
/// tensor.extract of an embedding, may read a whole tensor or have effects.
static bool hasOnlyScalarOps(linalg::LinalgOp op) {
  return llvm::all_of(op.getBlock()->without_terminator(), [](Operation &o) {
    return isa<linalg::IndexOp>(o) ||
           isa_and_nonnull<arith::ArithDialect, math::MathDialect>(
               o.getDialect());
  });
}

/// Whether to fuse the op that computes `operand` into the op that takes it.
/// Upstream has checked that this is possible: that all loops of the former are
/// parallel, among others.
static bool shouldFuse(OpOperand *operand) {
  auto result = dyn_cast<OpResult>(operand->get());
  auto producer = operand->get().getDefiningOp<linalg::LinalgOp>();
  auto consumer = dyn_cast<linalg::LinalgOp>(operand->getOwner());
  if (!producer || !consumer || !producer->hasOneUse() ||
      !hasOnlyScalarOps(producer))
    return false;

  // Every iteration of the consumer reads another element.
  AffineMap read = consumer.getMatchingIndexingMap(operand);
  if (!read.isPermutation())
    return false;

  int64_t producerDim = projectedAxis(describeKernel(producer));
  int64_t consumerDim = projectedAxis(describeKernel(consumer));
  if (producerDim < 0 || consumerDim < 0)
    return producerDim < 0 && consumerDim < 0;
  std::optional<unsigned> splitDim =
      producer.getIndexingMapMatchingResult(result).getResultPosition(
          getAffineDimExpr(producerDim, operand->getOwner()->getContext()));
  return splitDim && read.getDimPosition(*splitDim) == consumerDim;
}

struct FuseElementwisePass
    : impl::FuseElementwisePassBase<FuseElementwisePass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    linalg::populateElementwiseOpsFusionPatterns(patterns, shouldFuse);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

} // namespace dhir
} // namespace mlir
