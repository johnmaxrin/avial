#pragma once

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/Support/MathExtras.h"

#include <limits>

// The unit of work that convert-linalg-to-dhir and dhir-parallelize-tasks
// compare with their thresholds.

namespace mlir {
namespace scf {
class ParallelOp;
}
namespace dhir {

// Work that is not known at compile time (dynamic shapes, calls, loops in a
// linalg op's body) or does not fit; it counts as large.
constexpr int64_t kLargeWork = std::numeric_limits<int64_t>::max();

// What `op`, in the body of a loop or a linalg op, costs in units of work: one,
// or more for a math function, which is a call to libm or a long instruction
// sequence.
inline int64_t getOpCost(Operation *op) {
  constexpr int64_t kMathFunctionCost = 16;
  if (isa<math::AbsFOp, math::AbsIOp, math::CopySignOp, math::FmaOp>(op))
    return 1;
  return isa_and_nonnull<math::MathDialect>(op->getDialect())
             ? kMathFunctionCost
             : 1;
}

// `cost` times the trip counts, or kLargeWork if one is dynamic or the product
// overflows.
inline int64_t getWork(ArrayRef<int64_t> tripCounts, int64_t cost) {
  for (int64_t trips : tripCounts)
    if (ShapedType::isDynamic(trips) || llvm::MulOverflow(cost, trips, cost))
      return kLargeWork;
  return cost;
}

// One count per dimension, using kDynamic for unknown or overflowing spans.
SmallVector<int64_t, 4> getParallelTrips(scf::ParallelOp loop);

// Estimate one invocation, excluding repetitions of enclosing loops. A
// proposed distribution may move only a subset of the original body.
int64_t getLoopWork(Operation *loop);
int64_t getLoopWork(Operation *loop, ArrayRef<Operation *> body);

// What one iteration of the op costs: its body's ops, the terminator included,
// which stands for the store. The loads of the operands are not counted.
inline int64_t getBodyCost(linalg::LinalgOp op) {
  int64_t cost = 0;
  WalkResult loops = op.getBlock()->walk([&](Operation *nested) {
    if (isa<LoopLikeOpInterface, linalg::LinalgOp>(nested))
      return WalkResult::interrupt();
    cost += getOpCost(nested);
    return WalkResult::advance();
  });
  return loops.wasInterrupted() ? kLargeWork : cost;
}

} // namespace dhir
} // namespace mlir
