#include "analysis/projectedLoop.h"

#include "analysis/accessDependence.h"
#include "analysis/bodyWrites.h"
#include "analysis/collectiveControl.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::dhir {
namespace {
// Require a single chain of loops. Operations before and after an inner fold
// belong to the enclosing point, e.g. its initial value and final store.
bool appendAxis(Operation *loop, KernelDescription &kernel) {
  if (!kernel.domain.empty() &&
      loop->getParentOp() !=
          kernel.domain.back().iv.getParentRegion()->getParentOp())
    return false;
  KernelAxis axis;
  Builder b(loop->getContext());
  if (auto f = dyn_cast<scf::ForOp>(loop)) {
    if (f.getUnsignedCmp() || !f.getInductionVar().getType().isIndex() ||
        getConstantIntValue(f.getLowerBound()) != 0 ||
        getConstantIntValue(f.getStep()) != 1)
      return false;
    axis.iv = f.getInductionVar();
    axis.trips = getConstantIntValue(f.getUpperBound()).value_or(-1);
  } else {
    auto a = cast<affine::AffineForOp>(loop);
    if (!a.hasConstantBounds() || a.getConstantLowerBound() != 0 ||
        a.getStepAsInt() != 1)
      return false;
    axis.iv = a.getInductionVar();
    axis.trips = a.getConstantUpperBound();
  }
  if (axis.trips < 1 ||
      llvm::any_of(
          loop->getResultTypes(),
          [](Type type) { return !type.isIntOrIndexOrFloat(); }))
    return false;
  axis.lower = b.getIndexAttr(0);
  axis.upper = b.getIndexAttr(axis.trips);
  axis.step = b.getIndexAttr(1);
  kernel.domain.push_back(axis);
  return true;
}

// Normalize index arithmetic only when the entire expression is representable
// in the target signed index type. Narrowing and extension are never erased.
struct Coordinates {
  ArrayRef<KernelAxis> axes;
  int64_t limit;

  AffineExpr index(Value value, unsigned depth = 0) const {
    if (!value.getType().isIndex() || depth > 4)
      return {};
    auto *ctx = value.getContext();
    for (auto [i, axis] : llvm::enumerate(axes))
      if (value == axis.iv)
        return getAffineDimExpr(i, ctx);
    if (auto c = getConstantIntValue(value))
      return getAffineConstantExpr(*c, ctx);
    if (auto add = value.getDefiningOp<arith::AddIOp>()) {
      auto lhs = index(add.getLhs(), depth + 1);
      auto rhs = index(add.getRhs(), depth + 1);
      if (isa_and_nonnull<AffineDimExpr>(lhs) &&
          isa_and_nonnull<AffineDimExpr>(rhs))
        return lhs + rhs;
    }
    if (auto apply = value.getDefiningOp<affine::AffineApplyOp>()) {
      auto map = compose(apply.getMap(), apply.getMapOperands(), depth + 1);
      if (map)
        return map.getResult(0);
    }
    return {};
  }

  AffineMap compose(AffineMap map, ValueRange operands,
                    unsigned depth = 0) const {
    SmallVector<AffineExpr> indices;
    for (Value operand : operands) {
      auto expr = index(operand, depth);
      if (!expr)
        return {};
      indices.push_back(expr);
    }
    if (!map)
      return AffineMap::get(axes.size(), 0, indices,
                            axes.front().iv.getContext());
    auto replacements = ArrayRef(indices);
    return map.replaceDimsAndSymbols(replacements.take_front(map.getNumDims()),
                                     replacements.drop_front(map.getNumDims()),
                                     axes.size(), 0);
  }

  // Check all dimensions, even the ones that will be left unsliced.
  bool fits(AffineMap map, MemRefType type) const {
    if (!map || map.getNumResults() != type.getRank())
      return false;
    for (auto [i, expr] : llvm::enumerate(map.getResults())) {
      int64_t last;
      if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
        last = axes[dim.getPosition()].trips - 1;
      } else if (auto c = dyn_cast<AffineConstantExpr>(expr)) {
        last = c.getValue();
      } else {
        auto add = dyn_cast<AffineBinaryOpExpr>(expr);
        if (!add || add.getKind() != AffineExprKind::Add ||
            !isa<AffineDimExpr>(add.getLHS()) ||
            !isa<AffineDimExpr>(add.getRHS()))
          return false;
        auto x = cast<AffineDimExpr>(add.getLHS()).getPosition();
        auto y = cast<AffineDimExpr>(add.getRHS()).getPosition();
        if (llvm::AddOverflow(axes[x].trips - 1, axes[y].trips - 1, last))
          return false;
      }
      if (last < 0 || last > limit || last >= type.getDimSize(i))
        return false;
    }
    return true;
  }
};

// A direct store for every coordinate in a perfect prefix proves disjointness
// across those coordinates. An inner loop's carried state stays within a point.
std::optional<unsigned> outputPrefix(const KernelAccess &output,
                                     ArrayRef<KernelAxis> axes) {
  auto type = cast<MemRefType>(output.value.getType());
  unsigned prefix = 0;
  for (auto [i, expr] : llvm::enumerate(output.map.getResults())) {
    if (auto c = dyn_cast<AffineConstantExpr>(expr);
        c && type.getDimSize(i) == 1 && c.getValue() == 0)
      continue;
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (!dim || dim.getPosition() != prefix ||
        axes[prefix].trips != type.getDimSize(i))
      return std::nullopt;
    Value iv = axes[prefix].iv;
    auto *loop = iv.getParentRegion()->getParentOp();
    if (loop->getNumResults() ||
        (prefix &&
         !llvm::hasSingleElement(loop->getBlock()->without_terminator())))
      return std::nullopt;
    ++prefix;
  }
  if (!prefix)
    return std::nullopt;
  return prefix;
}
} // namespace

std::optional<KernelDescription> describeProjectedLoop(Operation *root) {
  if (!isa<scf::ForOp, affine::AffineForOp>(root))
    return std::nullopt;
  auto *parent = root->getParentOp();
  if (isa<scf::ForOp, affine::AffineForOp>(parent))
    parent = parent->getParentOp();
  if (!isa<func::FuncOp>(parent))
    return std::nullopt;
  auto kernel = describeKernel(root);
  if (kernel.unknownEffects || kernel.outputs.empty())
    return std::nullopt;
  kernel.domain.clear();
  auto walk = root->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<scf::ForOp, affine::AffineForOp>(op))
      return appendAxis(op, kernel) ? WalkResult::advance()
                                    : WalkResult::interrupt();
    if (getAccessOperands(op))
      return WalkResult::advance();
    if ((isa_and_nonnull<affine::AffineDialect>(op->getDialect()) &&
         !isa<affine::AffineApplyOp, affine::AffineYieldOp>(op)) ||
        op->getNumRegions() || !isMemoryEffectFree(op) ||
        llvm::any_of(op->getOperandTypes(), llvm::IsaPred<BaseMemRefType>) ||
        llvm::any_of(op->getResultTypes(), llvm::IsaPred<BaseMemRefType>))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return std::nullopt;
  auto width = DataLayout::closest(root).getTypeSizeInBits(
      kernel.domain.front().iv.getType());
  if (width.isScalable() || !width.getFixedValue() ||
      width.getFixedValue() > 64)
    return std::nullopt;
  Coordinates coordinates{kernel.domain, llvm::maxIntN(width.getFixedValue())};
  if (llvm::any_of(kernel.domain,
                   [&](auto &axis) { return axis.trips > coordinates.limit; }))
    return std::nullopt;

  // Keep read-only occurrences separate. Every operation touching a writable
  // binding must name exactly the same cell at a given output coordinate.
  SmallVector<KernelAccess> operands;
  kernel.inputs.clear();
  llvm::MapVector<Value, KernelAccess> destinations;
  for (auto access : kernel.accesses) {
    auto relation = getAccessOperands(access.site);
    auto type = dyn_cast<MemRefType>(access.value.getType());
    auto arg = dyn_cast<BlockArgument>(access.value);
    // Distinct entry arguments are covered by the common disjointness guard.
    // Other descriptors must denote independent allocations or constants.
    if (!relation || !type || !type.hasStaticShape() ||
        !type.getLayout().isIdentity() ||
        !definedOutsideScope(access.value, root) ||
        !((arg && arg.getOwner() == &parent->getRegion(0).front()) ||
          isFreshAllocation(access.value) ||
          (!access.writes && isDefinedConstantGlobal(access.value))))
      return std::nullopt;
    access.map = coordinates.compose(relation->map, relation->indices);
    if (!coordinates.fits(access.map, type))
      return std::nullopt;
    if (!llvm::is_contained(kernel.outputs, access.value)) {
      kernel.inputs.push_back(access.value);
      operands.push_back(access);
      continue;
    }
    auto [it, inserted] = destinations.try_emplace(access.value, access);
    if (!inserted) {
      auto &out = it->second;
      if (out.map != access.map)
        return std::nullopt;
      if (access.writes)
        out.site = access.site;
      out.reads |= access.reads;
      out.writes |= access.writes;
    }
  }
  unsigned parallel = 0;
  for (Value value : kernel.outputs) {
    auto it = destinations.find(value);
    if (it == destinations.end() || !it->second.writes)
      return std::nullopt;
    auto prefix = outputPrefix(it->second, kernel.domain);
    if (!prefix || (parallel && parallel != *prefix))
      return std::nullopt;
    parallel = *prefix;
    operands.push_back(it->second);
  }
  for (auto [i, axis] : llvm::enumerate(kernel.domain))
    axis.order = i < parallel ? KernelAxis::Parallel : KernelAxis::Reduction;
  kernel.accesses = std::move(operands);
  kernel.operandCount = kernel.accesses.size();
  llvm::erase_if(kernel.captured,
                 [](Value v) { return isa<BaseMemRefType>(v.getType()); });
  kernel.purePayload = true;
  return kernel;
}
} // namespace mlir::dhir
