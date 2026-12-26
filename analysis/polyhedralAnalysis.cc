#include "analysis/polyhedralAnalysis.h"

#include "analysis/bodyWrites.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/Analysis/Utils.h"

namespace mlir {
namespace dhir {

static bool mayAlias(Value v, ArrayRef<Value> bases) {
  SmallVector<Value> vBases;
  if (!collectUnderlyingMemRefs(v, vBases))
    return true;
  return llvm::any_of(vBases,
                      [&](Value b) { return llvm::is_contained(bases, b); });
}

const BufferAccess *findCarriedDependence(affine::AffineForOp loop,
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
      if (write.usesRow(iv) && other.usesRow(iv))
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
