#pragma once
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"

#include "analysis/arrayPartitionAnalysis.h"
#include "analysis/broadcastAnalysis.h"

namespace mlir {
namespace dhir {

// Whether an iteration of `loop` may access an element that another iteration
// writes, for the same iteration of the loops around `loop`. `accesses` are
// the loop's (collectBufferAccesses). What cannot be analysed counts as such a
// dependence. Two reads are none, and a store is also compared with itself:
// it may write one element in several iterations. Returns an access that
// takes part in a dependence, or null.
inline const BufferAccess *
findCarriedDependence(affine::AffineForOp loop,
                      ArrayRef<BufferAccess> accesses) {
  Value iv = loop.getInductionVar();
  unsigned depth = affine::getNestingDepth(loop) + 1;
  auto mayDepend = [&](const BufferAccess &src, const BufferAccess &dst) {
    return affine::checkMemrefAccessDependence(affine::MemRefAccess(src.op),
                                               affine::MemRefAccess(dst.op),
                                               depth)
               .value != affine::DependenceResult::NoDependence;
  };
  for (const BufferAccess &write : accesses) {
    if (!write.isWrite)
      continue;
    SmallVector<Value> bases;
    bool traced = collectUnderlyingMemRefs(write.memref, bases);
    for (const BufferAccess &other : accesses) {
      if (write.memref != other.memref) {
        // Two values that may stand for one buffer, whose subscripts cannot
        // be compared.
        if (!traced || mayAlias(other.memref, bases))
          return &write;
        continue;
      }
      // Different iterations access different rows.
      if (write.row == iv && other.row == iv)
        continue;
      if (!isa<affine::AffineStoreOp>(write.op) ||
          !isa<affine::AffineLoadOp, affine::AffineStoreOp>(other.op) ||
          mayDepend(write, other) || mayDepend(other, write))
        return &write;
    }
  }
  return nullptr;
}

} // namespace dhir
} // namespace mlir
