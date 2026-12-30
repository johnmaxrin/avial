#include "analysis/accessProof.h"
#include "analysis/accessDependence.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::dhir {

void registerAccessProofInterfaces(DialectRegistry &registry) {
  arith::registerValueBoundsOpInterfaceExternalModels(registry);
  affine::registerValueBoundsOpInterfaceExternalModels(registry);
  scf::registerValueBoundsOpInterfaceExternalModels(registry);
  memref::registerValueBoundsOpInterfaceExternalModels(registry);
}

namespace {

IntegerAttr constant(OpFoldResult value) {
  if (auto attr = dyn_cast<Attribute>(value))
    return dyn_cast<IntegerAttr>(attr);
  IntegerAttr attr;
  if (auto val = dyn_cast<Value>(value))
    matchPattern(val, m_Constant(&attr));
  return attr;
}

// Structural equality for pure non-affine expressions. Separate loads
// never compare equal.
bool samePureOperation(Value a, Value b) {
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

bool structurallyEqual(OpFoldResult lhs, OpFoldResult rhs, unsigned depth = 0) {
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

bool isIndex(OpFoldResult value) {
  if (auto attr = dyn_cast<Attribute>(value)) {
    auto integer = dyn_cast<IntegerAttr>(attr);
    return integer && integer.getType().isIndex();
  }
  auto val = dyn_cast<Value>(value);
  return val && val.getType().isIndex();
}

AccessProof equalExpressions(OpFoldResult lhs, OpFoldResult rhs,
                             unsigned &budget) {
  if (!lhs || !rhs)
    return {ProofStatus::Unknown, "missing-index"};
  if (lhs == rhs)
    return {ProofStatus::Proven, "identical-index"};
  auto a = constant(lhs);
  auto b = constant(rhs);
  if (a && b && a.getType() == b.getType())
    return {a.getValue() == b.getValue() ? ProofStatus::Proven
                                         : ProofStatus::Disproven,
            "constant-indices"};
  if (structurallyEqual(lhs, rhs))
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

// An exclusive upper bound sign-extended from iN is at most 2^(N-1)-1.
// This leaves room for iv + 1 in iN even when the trip count is dynamic.
std::optional<int64_t> signedUpperBound(OpFoldResult bound,
                                        unsigned depth = 6) {
  if (auto c = getConstantIntValue(bound))
    return c;
  auto value = dyn_cast<Value>(bound);
  if (!value || !depth)
    return std::nullopt;
  auto joined = [&](Value x, Value y) -> std::optional<int64_t> {
    auto a = signedUpperBound(x, depth - 1), b = signedUpperBound(y, depth - 1);
    if (!a || !b)
      return std::nullopt;
    return std::max(*a, *b);
  };
  if (auto max = value.getDefiningOp<arith::MaxSIOp>())
    return joined(max.getLhs(), max.getRhs());
  if (auto select = value.getDefiningOp<arith::SelectOp>())
    return joined(select.getTrueValue(), select.getFalseValue());
  auto cast = value.getDefiningOp<arith::IndexCastOp>();
  if (!cast)
    return std::nullopt;
  auto type = dyn_cast<IntegerType>(cast.getIn().getType());
  if (!type || type.getWidth() > 64)
    return std::nullopt;
  return llvm::maxIntN(type.getWidth());
}

// Use the full signed iteration domain. A conditional access may execute on a
// smaller set, but that cannot invalidate a proof over the enclosing loop.
bool fitsSignedIVRange(Value iv, int64_t offset, unsigned bits,
                       unsigned indexBits, OpFoldResult checkedDomainEnd) {
  auto arg = dyn_cast<BlockArgument>(iv);
  if (!arg)
    return false;
  Operation *owner = arg.getOwner()->getParentOp();
  std::optional<int64_t> lb, ub;
  if (auto loop = dyn_cast<scf::ForOp>(owner)) {
    if (loop.getInductionVar() != iv || loop.getUnsignedCmp())
      return false;
    lb = getConstantIntValue(loop.getLowerBound());
    ub = signedUpperBound(loop.getUpperBound());
  } else if (auto loop = dyn_cast<affine::AffineForOp>(owner)) {
    if (loop.getInductionVar() != iv || !loop.hasConstantBounds())
      return false;
    lb = loop.getConstantLowerBound();
    ub = loop.getConstantUpperBound();
  } else if (auto loop = dyn_cast<scf::ParallelOp>(owner)) {
    unsigned dim = arg.getArgNumber();
    if (dim >= loop.getNumLoops())
      return false;
    lb = getConstantIntValue(loop.getLowerBound()[dim]);
    ub = signedUpperBound(loop.getUpperBound()[dim]);
  }
  if (checkedDomainEnd) {
    lb = 0;
    ub = signedUpperBound(checkedDomainEnd);
  }
  if (!lb || !ub || *lb >= *ub || !llvm::isIntN(indexBits, *lb) ||
      !llvm::isIntN(indexBits, *ub))
    return false;
  const __int128 limit = __int128(1) << (bits - 1);
  return __int128(*lb) + offset >= -limit && __int128(*ub) + offset <= limit;
}

// Addition and subtraction preserve displacement modulo the index width.
// At narrower widths a later sign extension can change those low index bits.
// Check the cast and every intermediate result before crossing that boundary.
std::optional<int64_t> matchIVOffset(Value value, Value iv, unsigned depth,
                                     OpFoldResult checkedDomainEnd = {}) {
  if (value == iv)
    return 0;
  if (!depth)
    return std::nullopt;
  auto integer = dyn_cast<IntegerType>(value.getType());
  if (integer && integer.getWidth() > 64)
    return std::nullopt;
  Value base;
  __int128 delta = 0;
  if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
    base = cast.getIn();
  } else if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    if (auto c = getConstantIntValue(add.getRhs())) {
      base = add.getLhs();
      delta = *c;
    } else if (auto c = getConstantIntValue(add.getLhs())) {
      base = add.getRhs();
      delta = *c;
    }
  } else if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
    if (auto c = getConstantIntValue(sub.getRhs())) {
      base = sub.getLhs();
      delta = -__int128(*c);
    }
  }
  if (!base)
    return std::nullopt;
  auto offset = matchIVOffset(base, iv, depth - 1, checkedDomainEnd);
  if (!offset)
    return std::nullopt;
  delta += *offset;
  if (delta < INT64_MIN || delta > INT64_MAX)
    return std::nullopt;
  if (integer) {
    auto layout = DataLayout::closest(value.getDefiningOp());
    auto indexBits = layout.getTypeSizeInBits(iv.getType()).getFixedValue();
    if (integer.getWidth() < indexBits &&
        !fitsSignedIVRange(iv, delta, integer.getWidth(), indexBits,
                           checkedDomainEnd))
      return std::nullopt;
  }
  return static_cast<int64_t>(delta);
}

} // namespace

std::optional<int64_t> constantIVOffset(Value index, Value iv) {
  if (!index || !iv || !iv.getType().isIndex() || !index.getType().isIndex())
    return std::nullopt;
  return matchIVOffset(index, iv, 32);
}

// Check the comparison in the type in which it executes. The caller only
// removes it on the interior of a zero-based unit-step loop.
bool provesInteriorNeighbor(Value condition, Value iv, int64_t delta) {
  auto cmp = condition.getDefiningOp<arith::CmpIOp>();
  auto loop = dyn_cast<scf::ForOp>(iv.getParentRegion()->getParentOp());
  if (!cmp || !loop || loop.getInductionVar() != iv ||
      !iv.getType().isIndex() || loop.getUnsignedCmp() ||
      getConstantIntValue(loop.getLowerBound()) != 0 ||
      getConstantIntValue(loop.getStep()) != 1)
    return false;
  Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
  auto integer = dyn_cast<IntegerType>(lhs.getType());
  if (integer && (integer.getWidth() > 64 ||
                  integer.getWidth() > DataLayout::closest(cmp)
                                           .getTypeSizeInBits(iv.getType())
                                           .getFixedValue()))
    return false;
  if (matchIVOffset(lhs, iv, 32) != 0)
    return false;
  if (delta == -1)
    return cmp.getPredicate() == arith::CmpIPredicate::sgt &&
           getConstantIntValue(rhs) == 0;
  if (delta != 1 || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return false;

  Value upper = loop.getUpperBound();
  if (auto ub = getConstantIntValue(upper))
    return *ub > 0 && getConstantIntValue(rhs) == *ub - 1;
  if (!integer)
    return constantIVOffset(rhs, upper) == -1;
  // A sign-extended upper bound is positive on a nonempty iteration domain,
  // so subtracting one in its source type cannot underflow there.
  auto cast = upper.getDefiningOp<arith::IndexCastOp>();
  if (!cast || cast.getIn().getType() != integer)
    return false;
  Value bound = cast.getIn();
  if (auto sub = rhs.getDefiningOp<arith::SubIOp>())
    return sub.getLhs() == bound && getConstantIntValue(sub.getRhs()) == 1;
  if (auto add = rhs.getDefiningOp<arith::AddIOp>())
    return (add.getLhs() == bound && getConstantIntValue(add.getRhs()) == -1) ||
           (add.getRhs() == bound && getConstantIntValue(add.getLhs()) == -1);
  return false;
}

bool definedOutsideScope(Value value, Operation *scope) {
  if (!value || !scope)
    return false;
  auto *owner = value.getParentRegion()->getParentOp();
  return owner && !scope->isAncestor(owner);
}

bool supportsRuntimeDisjointMemRef(Value value, Operation *scope) {
  return definedOutsideScope(value, scope) &&
         supportsRuntimeDisjointLayout(value);
}

bool supportsRuntimeDisjointLayout(Value value) {
  // The host span calculation extracts addresses as index and uses i64.
  if (DataLayout::closest(value.getParentRegion()->getParentOp())
          .getTypeSizeInBits(IndexType::get(value.getContext())) != 64)
    return false;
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

AccessProof equalIndexExpressions(OpFoldResult lhs, OpFoldResult rhs) {
  unsigned budget = 64;
  return equalExpressions(lhs, rhs, budget);
}

bool matchesIntervalSize(OpFoldResult size, OpFoldResult start,
                         OpFoldResult end) {
  auto lo = getConstantIntValue(start), hi = getConstantIntValue(end);
  if (lo && hi) {
    if (*lo < 0 || *hi < *lo)
      return false;
    if (auto n = getConstantIntValue(size))
      return *n == *hi - *lo;
  }
  if (lo == 0 && equalIndexExpressions(size, end).isProven())
    return true;
  auto value = dyn_cast<Value>(size);
  if (auto sub = value ? value.getDefiningOp<arith::SubIOp>() : nullptr)
    if (equalIndexExpressions(sub.getLhs(), end).isProven() &&
        equalIndexExpressions(sub.getRhs(), start).isProven())
      return true;
  if (!isIndex(start) || !isIndex(end) || !isIndex(size))
    return false;
  using Var = ValueBoundsConstraintSet::Variable;
  auto *ctx = size.getContext();
  auto span =
      AffineMap::get(2, 0, getAffineDimExpr(1, ctx) - getAffineDimExpr(0, ctx));
  auto eq = ValueBoundsConstraintSet::areEqual(
      Var(size), Var(span, {Var(start), Var(end)}));
  return succeeded(eq) && *eq;
}

bool matchesDimension(OpFoldResult size, Value buffer, int64_t dim) {
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!type || dim < 0 || dim >= type.getRank() || !isIndex(size))
    return false;
  if (!type.isDynamicDim(dim))
    if (auto c = getConstantIntValue(size))
      return *c == type.getDimSize(dim);
  auto v = dyn_cast<Value>(size);
  if (auto d = v ? v.getDefiningOp<memref::DimOp>() : nullptr)
    if (d.getSource() == buffer && d.getConstantIndex() == dim)
      return true;
  using Var = ValueBoundsConstraintSet::Variable;
  auto eq = ValueBoundsConstraintSet::areEqual(Var(size), Var(buffer, dim));
  return succeeded(eq) && *eq;
}

AccessProof disjointStorage(AliasAnalysis &analysis, Value lhs, Value rhs) {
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

std::pair<int64_t, int64_t> StaticViewLayout::span(int64_t dim, int64_t start,
                                                   int64_t end) const {
  assert(dim == -1 || (dim >= 0 && size_t(dim) < shape.size() && start >= 0 &&
                       start < end && end <= shape[dim]));
  int64_t first = offset, last = offset;
  for (auto [d, stride] : llvm::enumerate(strides)) {
    bool sliced = static_cast<int64_t>(d) == dim;
    first += (sliced ? start : 0) * stride;
    last += ((sliced ? end : shape[d]) - 1) * stride;
  }
  return {first, last + 1};
}

std::optional<StaticViewLayout> getStaticViewLayout(Value view) {
  auto type = dyn_cast<MemRefType>(view.getType());
  StaticViewLayout layout;
  if (!type || !type.hasStaticShape() ||
      failed(type.getStridesAndOffset(layout.strides, layout.offset)) ||
      layout.offset < 0)
    return std::nullopt;
  // Check the largest possible exclusive endpoint once. All terms for
  // subranges are nonnegative and bounded by the corresponding full term.
  int64_t last = layout.offset;
  for (auto [size, stride] : llvm::zip_equal(type.getShape(), layout.strides)) {
    int64_t distance;
    if (size <= 0 || stride <= 0 ||
        llvm::MulOverflow(size - 1, stride, distance) ||
        llvm::AddOverflow(last, distance, last))
      return std::nullopt;
  }
  if (last == INT64_MAX)
    return std::nullopt;
  // These operations keep the aligned pointer and element units. Stop at
  // any other descriptor, including byte views and reinterpretations.
  while (auto *def = view.getDefiningOp()) {
    if (!isa<memref::SubViewOp, memref::ExpandShapeOp, memref::CollapseShapeOp,
             memref::CastOp>(def))
      break;
    view = cast<ViewLikeOpInterface>(def).getViewSource();
  }
  layout.base = view;
  llvm::append_range(layout.shape, type.getShape());
  return layout;
}

bool disjointStaticSubviews(Value lhs, Value rhs, Operation *backedge) {
  if (!lhs || !rhs || lhs == rhs)
    return false;
  auto stable = [&](Value value) {
    return !backedge || definedOutsideScope(value, backedge);
  };
  // Static N-D boxes can be disjoint even if their bounding spans overlap.
  auto a = lhs.getDefiningOp<memref::SubViewOp>();
  auto b = rhs.getDefiningOp<memref::SubViewOp>();
  auto staticBox = [](memref::SubViewOp view) {
    return !llvm::any_of(view.getStaticOffsets(), ShapedType::isDynamic) &&
           !llvm::any_of(view.getStaticSizes(), ShapedType::isDynamic) &&
           llvm::all_of(view.getStaticStrides(),
                        [](int64_t n) { return n == 1; });
  };
  if (a && b && a.getSource() == b.getSource() && stable(a.getSource()) &&
      staticBox(a) && staticBox(b)) {
    auto overlap = ValueBoundsConstraintSet::areOverlappingSlices(
        a.getContext(), HyperrectangularSlice(a), HyperrectangularSlice(b));
    return succeeded(overlap) && !*overlap;
  }
  // For different reshape paths compare absolute spans in element units.
  auto x = getStaticViewLayout(lhs), y = getStaticViewLayout(rhs);
  if (!x || !y || x->base != y->base || !stable(x->base))
    return false;
  return x->span().second <= y->offset || y->span().second <= x->offset;
}

// Prove a signed lower bound on the *actual* index, without expanding
// modular arithmetic in the operands of a cut. An absent floor denotes 0.
static bool atLeast(Value value, Value floor = {}) {
  SmallVector<Value> pending{value};
  DenseSet<Value> seen;
  while (!pending.empty() && seen.size() < 128) {
    Value v = pending.pop_back_val();
    if (v == floor || (!floor && getConstantIntValue(v).value_or(-1) >= 0))
      return true;
    if (!seen.insert(v).second)
      continue;
    if (auto max = v.getDefiningOp<arith::MaxSIOp>()) {
      pending.push_back(max.getRhs());
      pending.push_back(max.getLhs());
    }
  }
  return false;
}

bool disjointSubviews(Value lhs, Value rhs, Operation *backedge) {
  if (disjointStaticSubviews(lhs, rhs, backedge))
    return true;
  if (!lhs || !rhs || lhs == rhs)
    return false;
  auto a = lhs.getDefiningOp<memref::SubViewOp>();
  auto b = rhs.getDefiningOp<memref::SubViewOp>();
  if (!a || !b || a.getSource() != b.getSource() ||
      !a.getSourceType().getLayout().isIdentity() ||
      (backedge && (!definedOutsideScope(lhs, backedge) ||
                    !definedOutsideScope(rhs, backedge))))
    return false;
  // Separation on a single axis suffices even when the other extents
  // are unknown (for example a dynamic row width).
  for (int64_t i = 0; i < a.getSourceType().getRank(); ++i) {
    auto left = a.getStaticOffsets()[i], right = b.getStaticOffsets()[i];
    auto n = a.getStaticSizes()[i], m = b.getStaticSizes()[i];
    if (left >= 0 && right >= 0 && n >= 0 && m >= 0 &&
        a.getStaticStrides()[i] == 1 && b.getStaticStrides()[i] == 1 &&
        (__int128(left) + n <= right || __int128(right) + m <= left))
      return true;
  }
  auto before = [](memref::SubViewOp x, memref::SubViewOp y) {
    auto start = dyn_cast<Value>(x.getMixedOffsets().front());
    auto size = dyn_cast<Value>(x.getMixedSizes().front());
    auto next = dyn_cast<Value>(y.getMixedOffsets().front());
    if (!start || !size || !next || x.getStaticStrides().front() != 1 ||
        y.getStaticStrides().front() != 1)
      return false;
    auto diff = size.getDefiningOp<arith::SubIOp>();
    // 0 <= start <= end <= next also proves that end-start cannot wrap.
    return diff && diff.getRhs() == start && atLeast(start) &&
           atLeast(diff.getLhs(), start) && atLeast(next, diff.getLhs());
  };
  return a.getSourceType().getRank() && (before(a, b) || before(b, a));
}

AccessProof shardRegionContains(Value owned, Value needed, bool requireEqual) {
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
    if (isIndex(ao) && isIndex(as) && isIndex(bo) && isIndex(bs)) {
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

std::optional<SlabRegion> getSlabRegion(Value view, int64_t axis) {
  auto sub = view.getDefiningOp<memref::SubViewOp>();
  if (!sub || axis < 0 || axis >= sub.getSourceType().getRank() ||
      sub.getType().getRank() != sub.getSourceType().getRank())
    return std::nullopt;
  auto offsets = sub.getMixedOffsets(), sizes = sub.getMixedSizes();
  // Static entries of mixed offset/size lists are i64 storage attributes.
  // Convert them to logical index constants before comparing with SSA values.
  for (auto &entry : llvm::concat<OpFoldResult>(offsets, sizes))
    if (auto attr = dyn_cast<Attribute>(entry))
      entry = Builder(view.getContext())
                  .getIndexAttr(cast<IntegerAttr>(attr).getInt());
  for (auto stride : sub.getMixedStrides())
    if (getConstantIntValue(stride) != std::optional<int64_t>(1))
      return std::nullopt;
  for (int64_t dim = 0; dim < sub.getSourceType().getRank(); ++dim) {
    if (dim == axis)
      continue;
    if (getConstantIntValue(offsets[dim]) != std::optional<int64_t>(0))
      return std::nullopt;
    if (!matchesDimension(sizes[dim], sub.getSource(), dim))
      return std::nullopt;
  }
  return SlabRegion{view, sub.getSource(), axis, offsets[axis], sizes[axis]};
}

FailureOr<int64_t> accessDisplacement(Operation *op, int64_t axis, Value iv,
                                      OpFoldResult origin,
                                      OpFoldResult checkedDomainEnd) {
  auto operandsInfo = getAccessOperands(op);
  if (!operandsInfo || axis < 0 || !iv.getType().isIndex() || !isIndex(origin))
    return failure();
  AffineMap map;
  SmallVector<ValueBoundsConstraintSet::Variable> operands;
  auto indices = operandsInfo->indices;
  if (auto access = operandsInfo->map) {
    if (axis >= int64_t(access.getNumResults()))
      return failure();
    for (Value value : indices)
      operands.emplace_back(value);
    auto expr =
        access.getResult(axis) -
        getAffineSymbolExpr(access.getNumSymbols(), op->getContext()) -
        getAffineSymbolExpr(access.getNumSymbols() + 1, op->getContext());
    map = AffineMap::get(access.getNumDims(), access.getNumSymbols() + 2, expr);
  } else {
    if (axis >= int64_t(indices.size()))
      return failure();
    if (getConstantIntValue(origin) == 0)
      if (auto delta = matchIVOffset(indices[axis], iv, 32, checkedDomainEnd))
        return *delta;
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

SmallVector<Value> positiveConjuncts(Value condition) {
  SmallVector<Value> terms, worklist{condition};
  DenseSet<Value> seen;
  while (!worklist.empty()) {
    Value term = worklist.pop_back_val();
    if (!seen.insert(term).second)
      continue;
    if (auto both = term.getDefiningOp<arith::AndIOp>()) {
      worklist.push_back(both.getRhs());
      worklist.push_back(both.getLhs());
    } else {
      terms.push_back(term);
    }
  }
  return terms;
}

bool isContainedView(Operation *op) {
  return isa<memref::SubViewOp, memref::CastOp, memref::MemorySpaceCastOp,
             memref::ExpandShapeOp, memref::CollapseShapeOp>(op);
}

bool isSameOrSafeViewOf(Value view, Value guarded) {
  while (view) {
    if (view == guarded)
      return true;
    auto step = view.getDefiningOp<ViewLikeOpInterface>();
    if (!step || !isContainedView(step))
      return false;
    view = step.getViewSource();
  }
  return false;
}

} // namespace mlir::dhir
