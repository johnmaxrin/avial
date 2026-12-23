#ifndef DHIR_ACCESS_DEPENDENCE_H
#define DHIR_ACCESS_DEPENDENCE_H

#include "accessProof.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::dhir {

// Scalar accesses in each named memref's coordinates; predicates are ignored conservatively.
struct ScalarAccess {
  Operation *op;
  Value memref;
  SmallVector<Value> indices;
  bool writes;
};

struct ScalarAccessSummary {
  AccessProof proof{ProofStatus::Unknown, "unsupported-scalar-effect"};
  SmallVector<ScalarAccess> accesses;
  SmallVector<Value> reads, writes;
};

inline ScalarAccessSummary summarizeScalarAccesses(
    Operation *scope, llvm::function_ref<bool(Operation *)> supportedRegion) {
  ScalarAccessSummary summary;
  llvm::SetVector<Value> reads, writes;
  bool supported = true;
  scope->walk([&](Operation *op) {
    if (op == scope) return;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      summary.accesses.push_back({op, load.getMemRef(),
                                 SmallVector<Value>(load.getIndices()), false});
      reads.insert(load.getMemRef());
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      summary.accesses.push_back({op, store.getMemRef(),
                                 SmallVector<Value>(store.getIndices()), true});
      writes.insert(store.getMemRef());
    } else if (isa<CallOpInterface>(op) ||
               (op->getNumRegions() ? !supportedRegion(op) : !isMemoryEffectFree(op)))
      supported = false;
  });
  summary.reads = reads.takeVector();
  summary.writes = writes.takeVector();
  if (supported)
    summary.proof = {ProofStatus::Proven, "supported-scalar-effects"};
  return summary;
}

// Proves two accesses to the same memref are disjoint across iterations of iv
// via a shared injective coordinate. Callers verify layout injectivity separately.
inline AccessProof disjointIterationSlices(ValueRange lhs, ValueRange rhs,
                                           Value iv) {
  if (!iv || !iv.getType().isIndex())
    return {ProofStatus::Unknown, "unsupported-induction-type"};
  if (lhs.size() != rhs.size())
    return {ProofStatus::Unknown, "different-access-ranks"};
  for (auto [a, b] : llvm::zip(lhs, rhs)) {
    if (!a.getType().isIndex() || !b.getType().isIndex()) continue;
    auto da = ValueBoundsConstraintSet::computeConstantDelta(a, iv);
    auto db = ValueBoundsConstraintSet::computeConstantDelta(b, iv);
    if (succeeded(da) && succeeded(db) && *da == *db)
      return {ProofStatus::Proven, "shared-injective-coordinate"};
  }
  return {ProofStatus::Unknown, "unknown-iteration-separation"};
}

// Checks whether source in an earlier iteration can constrain target in a later
// iteration of loop. Failure never implies independence.
inline AccessProof noForwardDependence(Operation *source, Operation *target,
                                      affine::AffineForOp loop,
                                      AliasAnalysis &aliases) {
  if (!isa<affine::AffineLoadOp, affine::AffineStoreOp>(source) ||
      !isa<affine::AffineLoadOp, affine::AffineStoreOp>(target))
    return {ProofStatus::Unknown, "non-affine-access"};
  affine::MemRefAccess src(source), dst(target);
  if (!src.isStore() && !dst.isStore())
    return {ProofStatus::Proven, "read-only-accesses"};
  if (src.memref != dst.memref)
    return disjointStorage(aliases, src.memref, dst.memref);
  auto type = cast<MemRefType>(src.memref.getType());
  if (!type.getLayout().isIdentity())
    return {ProofStatus::Unknown, "unsupported-access-layout"};
  unsigned depth = 1;
  for (Operation *p = loop->getParentOp(); p; p = p->getParentOp())
    if (isa<affine::AffineForOp>(p))
      ++depth;
  auto result = affine::checkMemrefAccessDependence(src, dst, depth);
  if (result.value == affine::DependenceResult::NoDependence)
    return {ProofStatus::Proven, "no-affine-dependence"};
  if (result.value == affine::DependenceResult::HasDependence)
    return {ProofStatus::Disproven, "affine-dependence"};
  return {ProofStatus::Unknown, "unknown-affine-dependence"};
}

} // namespace mlir::dhir

#endif
