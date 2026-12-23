#ifndef DHIR_ACCESS_PROOF_H
#define DHIR_ACCESS_PROOF_H

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"

namespace mlir::dhir {

// Unknown is not a negative proof; elide transfers or reorder only on Proven.
enum class ProofStatus { Proven, Disproven, Unknown };

struct AccessProof {
  ProofStatus status;
  llvm::StringLiteral reason;
  bool isProven() const { return status == ProofStatus::Proven; }
};

inline void registerAccessProofInterfaces(DialectRegistry &registry) {
  arith::registerValueBoundsOpInterfaceExternalModels(registry);
  affine::registerValueBoundsOpInterfaceExternalModels(registry);
  scf::registerValueBoundsOpInterfaceExternalModels(registry);
  memref::registerValueBoundsOpInterfaceExternalModels(registry);
}

namespace access_proof_detail {

inline IntegerAttr constant(OpFoldResult value) {
  if (auto attr = dyn_cast<Attribute>(value))
    return dyn_cast<IntegerAttr>(attr);
  IntegerAttr attr;
  if (auto val = dyn_cast<Value>(value))
    matchPattern(val, m_Constant(&attr));
  return attr;
}

// Structural equality for pure non-affine expressions; never equates separate loads.
inline bool samePureOperation(Value a, Value b) {
  if (!a || !b || a.getType() != b.getType())
    return false;
  Operation *aOp = a.getDefiningOp();
  Operation *bOp = b.getDefiningOp();
  if (!aOp || !bOp || aOp->getNumRegions() || bOp->getNumRegions() ||
      aOp->getName() != bOp->getName() || !isPure(aOp) || !isPure(bOp) ||
      aOp->getAttrDictionary() != bOp->getAttrDictionary() ||
      aOp->getNumOperands() != bOp->getNumOperands() ||
      cast<OpResult>(a).getResultNumber() != cast<OpResult>(b).getResultNumber())
    return false;
  return true;
}

inline bool structurallyEqual(OpFoldResult lhs, OpFoldResult rhs,
                              unsigned depth = 0) {
  if (lhs == rhs)
    return true;
  if (depth >= 12)
    return false;
  auto a = dyn_cast<Value>(lhs);
  auto b = dyn_cast<Value>(rhs);
  if (!samePureOperation(a, b))
    return false;
  for (auto [x, y] : llvm::zip(a.getDefiningOp()->getOperands(),
                              b.getDefiningOp()->getOperands()))
    if (!structurallyEqual(x, y, depth + 1))
      return false;
  return true;
}

inline bool isIndex(OpFoldResult value) {
  if (auto attr = dyn_cast<Attribute>(value)) {
    auto integer = dyn_cast<IntegerAttr>(attr);
    return integer && integer.getType().isIndex();
  }
  auto val = dyn_cast<Value>(value);
  return val && val.getType().isIndex();
}

inline AccessProof equalExpressions(OpFoldResult lhs, OpFoldResult rhs,
                                    unsigned &budget) {
  if (!lhs || !rhs)
    return {ProofStatus::Unknown, "missing-index"};
  if (lhs == rhs)
    return {ProofStatus::Proven, "identical-index"};
  auto a = access_proof_detail::constant(lhs);
  auto b = access_proof_detail::constant(rhs);
  if (a && b && a.getType() == b.getType())
    return {a.getValue() == b.getValue() ? ProofStatus::Proven
                                       : ProofStatus::Disproven,
            "constant-indices"};
  if (access_proof_detail::structurallyEqual(lhs, rhs))
    return {ProofStatus::Proven, "structural-index-equality"};
  if (!budget)
    return {ProofStatus::Unknown, "index-proof-budget"};
  --budget;
  if (isIndex(lhs) && isIndex(rhs)) {
    auto equal = ValueBoundsConstraintSet::areEqual(
        ValueBoundsConstraintSet::Variable(lhs),
        ValueBoundsConstraintSet::Variable(rhs));
    if (succeeded(equal))
      return {*equal ? ProofStatus::Proven : ProofStatus::Disproven,
              "value-bounds-index-equality"};
  }

  // Recurse through pure ops not modeled by ValueBounds (e.g., shrui).
  // Mismatched operands remain Unknown.
  auto aValue = dyn_cast<Value>(lhs), bValue = dyn_cast<Value>(rhs);
  if (samePureOperation(aValue, bValue)) {
    bool allEqual = true;
    for (auto [x, y] : llvm::zip(aValue.getDefiningOp()->getOperands(),
                                bValue.getDefiningOp()->getOperands()))
      if (!equalExpressions(x, y, budget).isProven()) {
        allEqual = false;
        break;
      }
    if (allEqual)
      return {ProofStatus::Proven, "equal-pure-operands"};
  }
  return {ProofStatus::Unknown, "unknown-index-equality"};
}

} // namespace access_proof_detail

// Stateless: ValueBounds constraints are invalidated by IR mutation.
inline AccessProof equalIndexExpressions(OpFoldResult lhs, OpFoldResult rhs) {
  unsigned budget = 64;
  return access_proof_detail::equalExpressions(lhs, rhs, budget);
}

// Checks storage disjointness; MayAlias remains Unknown.
inline AccessProof disjointStorage(AliasAnalysis &analysis, Value lhs,
                                   Value rhs) {
  if (!lhs || !rhs)
    return {ProofStatus::Unknown, "missing-storage"};
  if (lhs == rhs)
    return {ProofStatus::Disproven, "identical-storage"};
  AliasResult result = analysis.alias(lhs, rhs);
  if (result.isNo())
    return {ProofStatus::Proven, "no-alias"};
  if (result.isMust() || result.isPartial())
    return {ProofStatus::Disproven, "aliasing-storage"};
  return {ProofStatus::Unknown, "may-alias"};
}

} // namespace mlir::dhir

#endif
