#ifndef DHIR_ACCESS_DEPENDENCE_H
#define DHIR_ACCESS_DEPENDENCE_H

#include "accessProof.h"
#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>
#include <optional>

namespace mlir::dhir {

// Scalar accesses in each named memref's coordinates; predicates are ignored
// conservatively. Whole-buffer ops (e.g., memref.copy) leave `indices` empty.
struct ScalarAccess {
  Operation *op;
  Value memref;
  SmallVector<Value> indices;
  bool writes;
  bool conditional = false;
};

struct ScalarAccessSummary {
  AccessProof proof{ProofStatus::Unknown, "unsupported-scalar-effect"};
  SmallVector<ScalarAccess> accesses;
  SmallVector<Value> reads, writes;
};

inline bool isConditionallyNested(Operation *op, Operation *scope) {
  for (Operation *p = op->getParentOp(); p && p != scope; p = p->getParentOp())
    if (isa<scf::IfOp>(p))
      return true;
  return false;
}

inline ScalarAccessSummary
summarizeScalarAccesses(Operation *scope,
                        llvm::function_ref<bool(Operation *)> supportedRegion) {
  ScalarAccessSummary summary;
  llvm::SetVector<Value> reads, writes;
  bool supported = true;
  scope->walk([&](Operation *op) {
    if (op == scope)
      return;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      summary.accesses.push_back({op, load.getMemRef(),
                                  SmallVector<Value>(load.getIndices()), false,
                                  isConditionallyNested(op, scope)});
      reads.insert(load.getMemRef());
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      summary.accesses.push_back({op, store.getMemRef(),
                                  SmallVector<Value>(store.getIndices()), true,
                                  isConditionallyNested(op, scope)});
      writes.insert(store.getMemRef());
    } else if (auto aload = dyn_cast<affine::AffineLoadOp>(op)) {
      SmallVector<Value> idx;
      if (aload.getAffineMap().isIdentity())
        idx.assign(aload.getMapOperands().begin(),
                   aload.getMapOperands().end());
      summary.accesses.push_back({op, aload.getMemRef(), std::move(idx), false,
                                  isConditionallyNested(op, scope)});
      reads.insert(aload.getMemRef());
    } else if (auto astore = dyn_cast<affine::AffineStoreOp>(op)) {
      SmallVector<Value> idx;
      if (astore.getAffineMap().isIdentity())
        idx.assign(astore.getMapOperands().begin(),
                   astore.getMapOperands().end());
      summary.accesses.push_back({op, astore.getMemRef(), std::move(idx), true,
                                  isConditionallyNested(op, scope)});
      writes.insert(astore.getMemRef());
    } else if (auto copy = dyn_cast<memref::CopyOp>(op)) {
      bool cond = isConditionallyNested(op, scope);
      summary.accesses.push_back({op, copy.getSource(), {}, false, cond});
      summary.accesses.push_back({op, copy.getTarget(), {}, true, cond});
      reads.insert(copy.getSource());
      writes.insert(copy.getTarget());
    } else if (isa<CallOpInterface>(op) ||
               (op->getNumRegions() ? !supportedRegion(op)
                                    : !isMemoryEffectFree(op)))
      supported = false;
  });
  summary.reads = reads.takeVector();
  summary.writes = writes.takeVector();
  if (supported)
    summary.proof = {ProofStatus::Proven, "supported-scalar-effects"};
  return summary;
}

namespace access_dep_detail {

// Extracts expr ≡ c * iv + d (mod 2^64) using unsigned arithmetic.
inline std::optional<std::pair<uint64_t, uint64_t>>
extractModularLinear(Value value, Value iv, unsigned depth = 0) {
  if (depth > 8 || !value || !value.getType().isIndex())
    return std::nullopt;
  if (value == iv)
    return std::make_pair(uint64_t(1), uint64_t(0));
  IntegerAttr attr;
  if (matchPattern(value, m_Constant(&attr)))
    return std::make_pair(uint64_t(0), static_cast<uint64_t>(attr.getInt()));
  Operation *op = value.getDefiningOp();
  if (!op || op->getNumOperands() != 2)
    return std::nullopt;
  auto lhs = extractModularLinear(op->getOperand(0), iv, depth + 1);
  auto rhs = extractModularLinear(op->getOperand(1), iv, depth + 1);
  if (!lhs || !rhs)
    return std::nullopt;
  if (isa<arith::AddIOp>(op))
    return std::make_pair(lhs->first + rhs->first, lhs->second + rhs->second);
  if (isa<arith::SubIOp>(op))
    return std::make_pair(lhs->first - rhs->first, lhs->second - rhs->second);
  if (isa<arith::MulIOp>(op)) {
    if (lhs->first == 0)
      return std::make_pair(lhs->second * rhs->first,
                            lhs->second * rhs->second);
    if (rhs->first == 0)
      return std::make_pair(lhs->first * rhs->second,
                            lhs->second * rhs->second);
  }
  return std::nullopt;
}

} // namespace access_dep_detail

// Proves two accesses to the same memref are disjoint across iterations of iv
// via a shared injective or residue-disjoint coordinate. Callers verify layout
// injectivity.
inline AccessProof disjointIterationSlices(ValueRange lhs, ValueRange rhs,
                                           Value iv) {
  if (!iv || !iv.getType().isIndex())
    return {ProofStatus::Unknown, "unsupported-induction-type"};
  if (lhs.empty() || rhs.empty() || lhs.size() != rhs.size())
    return {ProofStatus::Unknown, "different-or-whole-access-ranks"};
  for (auto [a, b] : llvm::zip(lhs, rhs)) {
    if (!a.getType().isIndex() || !b.getType().isIndex())
      continue;
    auto da = ValueBoundsConstraintSet::computeConstantDelta(a, iv);
    auto db = ValueBoundsConstraintSet::computeConstantDelta(b, iv);
    if (succeeded(da) && succeeded(db) && *da == *db)
      return {ProofStatus::Proven, "shared-injective-coordinate"};
    // Check c * iv + d (mod 2^64): injective if diff==0 and c odd; disjoint if
    // gcd(c,2^64) ∤ diff.
    auto la = access_dep_detail::extractModularLinear(a, iv);
    auto lb = access_dep_detail::extractModularLinear(b, iv);
    if (la && lb && la->first != 0 && la->first == lb->first) {
      uint64_t c = la->first;
      uint64_t diff = lb->second - la->second;
      unsigned tz = llvm::countr_zero(c);
      if (diff == 0 && tz == 0)
        return {ProofStatus::Proven, "shared-injective-coordinate"};
      if (tz > 0 && (diff & ((uint64_t(1) << tz) - 1)) != 0)
        return {ProofStatus::Proven, "disjoint-strided-coordinate"};
    }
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
