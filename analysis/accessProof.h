#ifndef DHIR_ACCESS_PROOF_H
#define DHIR_ACCESS_PROOF_H

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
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

// Structural equality for pure non-affine expressions; never equates separate
// loads.
inline bool samePureOperation(Value a, Value b) {
  if (!a || !b || a.getType() != b.getType())
    return false;
  Operation *aOp = a.getDefiningOp();
  Operation *bOp = b.getDefiningOp();
  if (!aOp || !bOp || aOp->getNumRegions() || bOp->getNumRegions() ||
      aOp->getName() != bOp->getName() || !isPure(aOp) || !isPure(bOp) ||
      aOp->getAttrDictionary() != bOp->getAttrDictionary() ||
      aOp->getNumOperands() != bOp->getNumOperands() ||
      cast<OpResult>(a).getResultNumber() !=
          cast<OpResult>(b).getResultNumber())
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

inline bool supportsRuntimeDisjointLayout(Value value) {
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || !type.getElementType().isIntOrFloat())
    return false;
  unsigned bits = type.getElementType().getIntOrFloatBitWidth();
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64)
    return false;
  if (auto space = type.getMemorySpace()) {
    auto integer = dyn_cast<IntegerAttr>(space);
    if (!integer || integer.getInt() != 0)
      return false;
  }
  SmallVector<int64_t> strides;
  int64_t offset;
  return succeeded(type.getStridesAndOffset(strides, offset));
}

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

// Compares direct, rank-preserving, unit-stride subviews of the same SSA
// source.
inline AccessProof shardRegionContains(Value owned, Value needed,
                                       bool requireEqual = false) {
  auto a = owned.getDefiningOp<memref::SubViewOp>();
  auto b = needed.getDefiningOp<memref::SubViewOp>();
  if (!a || !b || a.getSource() != b.getSource() ||
      a.getType().getRank() != a.getSourceType().getRank() ||
      b.getType().getRank() != b.getSourceType().getRank())
    return {ProofStatus::Unknown, "unsupported-shard-coordinates"};
  for (OpFoldResult stride : a.getMixedStrides())
    if (getConstantIntValue(stride) != std::optional<int64_t>(1))
      return {ProofStatus::Unknown, "unsupported-shard-stride"};
  for (OpFoldResult stride : b.getMixedStrides())
    if (getConstantIntValue(stride) != std::optional<int64_t>(1))
      return {ProofStatus::Unknown, "unsupported-shard-stride"};
  for (auto [ao, as, bo, bs] :
       llvm::zip(a.getMixedOffsets(), a.getMixedSizes(), b.getMixedOffsets(),
                 b.getMixedSizes())) {
    if (equalIndexExpressions(ao, bo).isProven() &&
        equalIndexExpressions(as, bs).isProven())
      continue;
    if (requireEqual)
      return {ProofStatus::Unknown, "unequal-shard-region"};
    auto x = getConstantIntValue(ao), n = getConstantIntValue(as);
    auto y = getConstantIntValue(bo), m = getConstantIntValue(bs);
    if (x && n && y && m && *n >= 0 && *m >= 0 && *x <= *y &&
        static_cast<__int128>(*y) + *m <= static_cast<__int128>(*x) + *n)
      continue;
    if (access_proof_detail::isIndex(ao) && access_proof_detail::isIndex(as) &&
        access_proof_detail::isIndex(bo) && access_proof_detail::isIndex(bs)) {
      auto *ctx = a.getContext();
      auto zero = ValueBoundsConstraintSet::Variable(
          IntegerAttr::get(IndexType::get(ctx), 0));
      auto va = ValueBoundsConstraintSet::Variable(ao);
      auto vn = ValueBoundsConstraintSet::Variable(as);
      auto vb = ValueBoundsConstraintSet::Variable(bo);
      auto vm = ValueBoundsConstraintSet::Variable(bs);
      auto sumMap = AffineMap::get(
          2, 0, getAffineDimExpr(0, ctx) + getAffineDimExpr(1, ctx));
      auto endA = ValueBoundsConstraintSet::Variable(sumMap, {va, vn});
      auto endB = ValueBoundsConstraintSet::Variable(sumMap, {vb, vm});
      if (ValueBoundsConstraintSet::compare(
              vn, ValueBoundsConstraintSet::ComparisonOperator::GE, zero) &&
          ValueBoundsConstraintSet::compare(
              vm, ValueBoundsConstraintSet::ComparisonOperator::GE, zero) &&
          ValueBoundsConstraintSet::compare(
              va, ValueBoundsConstraintSet::ComparisonOperator::LE, vb) &&
          ValueBoundsConstraintSet::compare(
              endB, ValueBoundsConstraintSet::ComparisonOperator::LE, endA))
        continue;
    }
    return {ProofStatus::Unknown, "unproven-shard-containment"};
  }
  return {ProofStatus::Proven, "contained-shard-region"};
}

// Rank-preserving slab in source coordinates covering full extents on other
// dims.
struct SlabRegion {
  Value view, base;
  int64_t axis;
  OpFoldResult offset, extent;
};

inline std::optional<SlabRegion> getSlabRegion(Value view, int64_t axis) {
  auto sub = view.getDefiningOp<memref::SubViewOp>();
  if (!sub || axis < 0 || axis >= sub.getSourceType().getRank() ||
      sub.getType().getRank() != sub.getSourceType().getRank())
    return std::nullopt;
  auto offsets = sub.getMixedOffsets(), sizes = sub.getMixedSizes();
  for (auto stride : sub.getMixedStrides())
    if (getConstantIntValue(stride) != std::optional<int64_t>(1))
      return std::nullopt;
  for (int64_t dim = 0; dim < sub.getSourceType().getRank(); ++dim) {
    if (dim == axis)
      continue;
    if (getConstantIntValue(offsets[dim]) != std::optional<int64_t>(0))
      return std::nullopt;
    auto equal = ValueBoundsConstraintSet::areEqual(
        ValueBoundsConstraintSet::Variable(sizes[dim]),
        ValueBoundsConstraintSet::Variable(sub.getSource(), dim));
    if (failed(equal) || !*equal)
      return std::nullopt;
  }
  return SlabRegion{view, sub.getSource(), axis, offsets[axis], sizes[axis]};
}

// Constant displacement from iv + origin proven via ValueBounds.
inline FailureOr<int64_t> accessDisplacement(Operation *op, int64_t axis,
                                             Value iv, OpFoldResult origin) {
  AffineMap map;
  SmallVector<ValueBoundsConstraintSet::Variable> operands;
  if (isa<affine::AffineLoadOp, affine::AffineStoreOp>(op)) {
    auto access = isa<affine::AffineLoadOp>(op)
                      ? cast<affine::AffineLoadOp>(op).getAffineMap()
                      : cast<affine::AffineStoreOp>(op).getAffineMap();
    if (axis < 0 || axis >= int64_t(access.getNumResults()))
      return failure();
    ValueRange values = isa<affine::AffineLoadOp>(op)
                            ? cast<affine::AffineLoadOp>(op).getMapOperands()
                            : cast<affine::AffineStoreOp>(op).getMapOperands();
    for (Value value : values)
      operands.emplace_back(value);
    auto expr =
        access.getResult(axis) -
        getAffineSymbolExpr(access.getNumSymbols(), op->getContext()) -
        getAffineSymbolExpr(access.getNumSymbols() + 1, op->getContext());
    map = AffineMap::get(access.getNumDims(), access.getNumSymbols() + 2, expr);
  } else {
    ValueRange indices;
    if (auto load = dyn_cast<memref::LoadOp>(op))
      indices = load.getIndices();
    else if (auto store = dyn_cast<memref::StoreOp>(op))
      indices = store.getIndices();
    else
      return failure();
    if (axis < 0 || axis >= int64_t(indices.size()))
      return failure();
    operands.emplace_back(indices[axis]);
    auto ctx = op->getContext();
    map =
        AffineMap::get(1, 2,
                       getAffineDimExpr(0, ctx) - getAffineSymbolExpr(0, ctx) -
                           getAffineSymbolExpr(1, ctx));
  }
  operands.emplace_back(iv);
  operands.emplace_back(origin);
  return ValueBoundsConstraintSet::computeConstantBound(
      presburger::BoundType::EQ,
      ValueBoundsConstraintSet::Variable(map, operands));
}

// Walks view ops that strictly stay inside their source's byte footprint.
// Excludes ReinterpretCastOp and ReshapeOp, which can alter bounds/offset.
inline bool isSameOrSafeViewOf(Value view, Value guarded) {
  Value cur = view;
  unsigned steps = 0;
  while (cur && steps++ < 16) {
    if (cur == guarded)
      return true;
    Operation *def = cur.getDefiningOp();
    if (!def)
      return false;
    if (auto sv = dyn_cast<memref::SubViewOp>(def))
      cur = sv.getSource();
    else if (auto cast = dyn_cast<memref::CastOp>(def))
      cur = cast.getSource();
    else if (auto msc = dyn_cast<memref::MemorySpaceCastOp>(def))
      cur = msc.getSource();
    else
      return false;
  }
  return false;
}

} // namespace mlir::dhir

#endif
