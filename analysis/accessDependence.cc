#include "analysis/accessDependence.h"

#include "mlir/Dialect/Affine/Analysis/AffineAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>
#include <optional>

namespace mlir::dhir {

std::optional<AccessOperands> getAccessOperands(Operation *op) {
  if (auto load = dyn_cast<affine::AffineLoadOp>(op))
    return AccessOperands{load.getMemRef(), load.getMapOperands(),
                          load.getAffineMap(), false};
  if (auto store = dyn_cast<affine::AffineStoreOp>(op))
    return AccessOperands{store.getMemRef(), store.getMapOperands(),
                          store.getAffineMap(), true};
  if (auto load = dyn_cast<memref::LoadOp>(op))
    return AccessOperands{load.getMemRef(), load.getIndices(), {}, false};
  if (auto store = dyn_cast<memref::StoreOp>(op))
    return AccessOperands{store.getMemRef(), store.getIndices(), {}, true};
  return std::nullopt;
}

std::optional<int64_t> constantIVOffset(AffineMap map, ValueRange operands,
                                        unsigned axis, Value iv) {
  if (!map)
    return axis < operands.size() ? constantIVOffset(operands[axis], iv)
                                  : std::nullopt;
  if (axis >= map.getNumResults())
    return std::nullopt;
  AffineExpr expr = map.getResult(axis);
  __int128 delta = 0;
  // Affine constants occur on the RHS of canonical additions. Do not infer
  // a ramp from a term in a sum that contains other varying operands.
  unsigned budget = 32;
  while (auto binary = dyn_cast<AffineBinaryOpExpr>(expr)) {
    auto constant = dyn_cast<AffineConstantExpr>(binary.getRHS());
    if (!budget-- || !constant || binary.getKind() != AffineExprKind::Add)
      return std::nullopt;
    delta += constant.getValue();
    expr = binary.getLHS();
  }
  unsigned pos;
  if (auto dim = dyn_cast<AffineDimExpr>(expr))
    pos = dim.getPosition();
  else if (auto sym = dyn_cast<AffineSymbolExpr>(expr))
    pos = map.getNumDims() + sym.getPosition();
  else
    return std::nullopt;
  auto offset = constantIVOffset(operands[pos], iv);
  if (!offset)
    return std::nullopt;
  delta += *offset;
  if (delta < INT64_MIN || delta > INT64_MAX)
    return std::nullopt;
  return static_cast<int64_t>(delta);
}

std::optional<int64_t> accessIVOffset(Operation *op, Value buffer,
                                      unsigned axis, Value iv) {
  auto access = getAccessOperands(op);
  if (!access || access->buffer != buffer)
    return std::nullopt;
  return constantIVOffset(access->map, access->indices, axis, iv);
}

static bool isConditionallyNested(Operation *op, Operation *scope) {
  if (op == scope)
    return false;
  for (Operation *p = op->getParentOp(); p && p != scope; p = p->getParentOp())
    if (isa<scf::IfOp>(p))
      return true;
  return false;
}

ScalarAccessSummary summarizeScfAccesses(Operation *scope) {
  return summarizeScalarAccesses(scope, [](Operation *op) {
    return isa<scf::ForOp, scf::IfOp, scf::WhileOp>(op);
  });
}

ScalarAccessSummary
summarizeScalarAccesses(Operation *scope,
                        llvm::function_ref<bool(Operation *)> supportedRegion) {
  ScalarAccessSummary summary;
  llvm::SetVector<Value> reads, writes;
  bool supported = true;
  scope->walk([&](Operation *op) {
    if (auto access = getAccessOperands(op)) {
      SmallVector<Value> indices;
      if (!access->map || access->map.isIdentity())
        llvm::append_range(indices, access->indices);
      summary.accesses.push_back({op, access->buffer, std::move(indices),
                                  access->writes,
                                  isConditionallyNested(op, scope)});
      (access->writes ? writes : reads).insert(access->buffer);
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

namespace {

// Addition, subtraction and multiplication preserve the low bits, so we can
// compute in uint64_t and reduce to the target index width at the end.
std::optional<std::pair<uint64_t, uint64_t>>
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

} // namespace

AccessProof disjointIterationSlices(ValueRange lhs, ValueRange rhs, Value iv) {
  if (!iv || !iv.getType().isIndex())
    return {ProofStatus::Unknown, "unsupported-induction-type"};
  if (lhs.empty() || rhs.empty() || lhs.size() != rhs.size())
    return {ProofStatus::Unknown, "different-or-whole-access-ranks"};
  for (auto [a, b] : llvm::zip(lhs, rhs)) {
    if (!a.getType().isIndex() || !b.getType().isIndex())
      continue;
    auto lhsOffset = constantIVOffset(a, iv);
    if (lhsOffset && lhsOffset == constantIVOffset(b, iv))
      return {ProofStatus::Proven, "shared-injective-coordinate"};
    auto da = ValueBoundsConstraintSet::computeConstantDelta(a, iv);
    auto db = ValueBoundsConstraintSet::computeConstantDelta(b, iv);
    if (succeeded(da) && succeeded(db) && *da == *db)
      return {ProofStatus::Proven, "shared-injective-coordinate"};
    auto la = extractModularLinear(a, iv);
    auto lb = extractModularLinear(b, iv);
    if (!la || !lb)
      continue;
    auto layout = DataLayout::closest(iv.getParentRegion()->getParentOp());
    auto bits = layout.getTypeSizeInBits(iv.getType());
    if (bits.isScalable() || !bits.getFixedValue() || bits.getFixedValue() > 64)
      continue;
    uint64_t mask = llvm::maskTrailingOnes<uint64_t>(bits.getFixedValue());
    uint64_t c = la->first & mask;
    if (!c || c != (lb->first & mask))
      continue;
    // Modulo 2^bits, odd strides are injective. Even strides cannot collide
    // when the offsets differ in the low bits that the stride always clears.
    uint64_t diff = (lb->second - la->second) & mask;
    unsigned tz = llvm::countr_zero(c);
    if (diff == 0 && tz == 0)
      return {ProofStatus::Proven, "shared-injective-coordinate"};
    if (diff & llvm::maskTrailingOnes<uint64_t>(tz))
      return {ProofStatus::Proven, "disjoint-strided-coordinate"};
  }
  return {ProofStatus::Unknown, "unknown-iteration-separation"};
}

AccessProof noForwardDependence(Operation *source, Operation *target,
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
