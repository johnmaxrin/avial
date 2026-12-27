#include "analysis/opCost.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::dhir {
SmallVector<int64_t, 4> getParallelTrips(scf::ParallelOp loop) {
  auto trips = [](OpFoldResult lb, OpFoldResult ub, OpFoldResult step) {
    std::optional<int64_t> first = getConstantIntValue(lb);
    std::optional<int64_t> end = getConstantIntValue(ub);
    std::optional<int64_t> by = getConstantIntValue(step);
    if (!first || !end || !by || *by <= 0)
      return ShapedType::kDynamic;
    if (*end <= *first)
      return int64_t{0};
    int64_t distance;
    if (llvm::SubOverflow(*end, *first, distance))
      return ShapedType::kDynamic;
    return llvm::divideCeilSigned(distance, *by);
  };
  SmallVector<int64_t, 4> counts;
  for (auto [lb, ub, step] : llvm::zip_equal(
           loop.getLowerBound(), loop.getUpperBound(), loop.getStep()))
    counts.push_back(trips(lb, ub, step));
  return counts;
}

/// How often the body of `loop` runs, or ShapedType::kDynamic.
static int64_t getTripCount(Operation *loop) {
  if (isa<scf::ForOp, affine::AffineForOp>(loop)) {
    auto count = cast<LoopLikeOpInterface>(loop).getStaticTripCount();
    if (!count || count->getActiveBits() > 63)
      return ShapedType::kDynamic;
    return static_cast<int64_t>(count->getZExtValue());
  }
  auto loopOp = dyn_cast<scf::ParallelOp>(loop);
  if (!loopOp)
    return ShapedType::kDynamic;
  int64_t product = 1;
  for (int64_t count : getParallelTrips(loopOp)) {
    if (ShapedType::isDynamic(count) ||
        llvm::MulOverflow(product, count, product))
      return ShapedType::kDynamic;
  }
  return product;
}

/// The work of a loop nest, in the units of getBodyCost: a store counts, but no
/// load or constant, and nothing that only computes indices. A memref.copy
/// counts as a store of each element.
int64_t getLoopWork(Operation *loop, ArrayRef<Operation *> body) {
  int64_t work = 0;
  for (Operation *child : body) {
    Operation &op = *child;
    int64_t cost = 0;
    if (op.getNumRegions() > 0)
      cost = isa<LoopLikeOpInterface, scf::IfOp, affine::AffineIfOp>(op)
                 ? getLoopWork(&op)
                 : kLargeWork;
    else if (isa<CallOpInterface>(op))
      cost = kLargeWork;
    else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      auto type = dyn_cast<MemRefType>(copy.getSource().getType());
      cost = type ? getWork(type.getShape(), 1) : kLargeWork;
    } else if (!op.hasTrait<OpTrait::IsTerminator>() &&
               !isa<memref::LoadOp, affine::AffineLoadOp, arith::ConstantOp>(
                   op) &&
               (op.getNumResults() == 0 ||
                !llvm::all_of(op.getResultTypes(), llvm::IsaPred<IndexType>)))
      cost = getOpCost(&op);
    if (cost == kLargeWork || llvm::AddOverflow(work, cost, work))
      return kLargeWork;
  }
  return isa<LoopLikeOpInterface>(loop) ? getWork(getTripCount(loop), work)
                                        : work;
}

int64_t getLoopWork(Operation *loop) {
  SmallVector<Operation *> body;
  for (Region &region : loop->getRegions())
    for (Operation &op : region.getOps())
      body.push_back(&op);
  return getLoopWork(loop, body);
}
} // namespace mlir::dhir
