#include "analysis/placementDemand.h"

#include "analysis/accessProof.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

namespace mlir::dhir {
namespace {
using Interval = std::pair<int64_t, int64_t>;

bool stable(Value value, Operation *backedge) {
  return !backedge || definedOutsideScope(value, backedge);
}

bool empty(const PlacedRegion &part) {
  auto type = dyn_cast<MemRefType>(part.view.getType());
  if (type && llvm::is_contained(type.getShape(), 0))
    return true;
  if (part.axis < 0 || !part.begin || !part.end)
    return false;
  auto begin = getConstantIntValue(part.begin);
  return part.begin == part.end ||
         (begin && begin == getConstantIntValue(part.end));
}

// Compare explicit cuts in the same coordinate system. A shared dynamic cut
// is a proof of adjacency only within the same invocation of its definition.
bool before(OpFoldResult end, OpFoldResult begin, Operation *backedge) {
  if (!end || !begin)
    return false;
  auto a = getConstantIntValue(end), b = getConstantIntValue(begin);
  if (a && b)
    return *a <= *b;
  auto invariant = [&](OpFoldResult bound) {
    return isa<Attribute>(bound) || stable(cast<Value>(bound), backedge);
  };
  return invariant(end) && invariant(begin) &&
         equalIndexExpressions(end, begin).isProven();
}

// Map either a direct interval or a unit-stride subview of it to its parent
// dimension. No trailing extents are needed to prove disjointness on this axis.
std::optional<Interval> intervalOn(const PlacedRegion &part, Value base,
                                   int64_t axis) {
  if (part.view == base) {
    if (part.axis != axis || !part.begin || !part.end)
      return std::nullopt;
    auto lo = getConstantIntValue(part.begin),
         hi = getConstantIntValue(part.end);
    if (!lo || !hi || *lo < 0 || *hi < *lo)
      return std::nullopt;
    return Interval(*lo, *hi);
  }
  auto view = part.view.getDefiningOp<memref::SubViewOp>();
  if (!view || view.getSource() != base || axis < 0 ||
      view.getSourceType().getRank() != view.getType().getRank() ||
      axis >= view.getType().getRank() || view.getStaticStrides()[axis] != 1)
    return std::nullopt;
  int64_t offset = view.getStaticOffsets()[axis];
  int64_t size = view.getStaticSizes()[axis];
  if (offset < 0 || size < 0 || offset > INT64_MAX - size)
    return std::nullopt;
  if (part.axis != axis)
    return Interval(offset, offset + size);
  auto sub = intervalOn(part, part.view, axis);
  if (!sub || sub->second > size)
    return std::nullopt;
  return Interval(offset + sub->first, offset + sub->second);
}

std::optional<Interval> span(const PlacedRegion &part,
                             const StaticViewLayout &layout) {
  if (part.axis < 0)
    return layout.span();
  auto range = intervalOn(part, part.view, part.axis);
  if (!range || range->first >= range->second ||
      static_cast<size_t>(part.axis) >= layout.shape.size() ||
      range->second > layout.shape[part.axis])
    return std::nullopt;
  return layout.span(part.axis, range->first, range->second);
}
} // namespace

bool disjointRegions(const PlacedRegion &a, const PlacedRegion &b,
                     Operation *backedge) {
  if (!a.view || !b.view)
    return false;
  if (empty(a) || empty(b))
    return true;
  if (a.view == b.view && stable(a.view, backedge))
    return a.axis >= 0 && a.axis == b.axis &&
           (before(a.end, b.begin, backedge) ||
            before(b.end, a.begin, backedge));
  if (disjointSubviews(a.view, b.view, backedge))
    return true;
  if (a.axis < 0 && b.axis < 0)
    return false;
  auto separate = [](const Interval &x, const Interval &y) {
    return x.second <= y.first || y.second <= x.first;
  };
  // A source trial can use a whole descriptor and a scheduled instance an
  // already rebased view. Resolve a common parent before comparing cuts.
  auto projected = [&](const PlacedRegion &part, const PlacedRegion &other) {
    if (part.axis < 0)
      return false;
    auto sub = other.view.getDefiningOp<memref::SubViewOp>();
    Value parent = sub ? sub.getSource() : other.view;
    if (!stable(parent, backedge))
      return false;
    auto x = intervalOn(part, parent, part.axis);
    auto y = intervalOn(other, parent, part.axis);
    return x && y && separate(*x, *y);
  };
  if (projected(a, b) || projected(b, a))
    return true;

  // Different reassociations (including a flattened consumer) can still
  // share the same aligned pointer and element units. Bounds are checked in
  // getStaticViewLayout before forming any slice span.
  auto x = getStaticViewLayout(a.view), y = getStaticViewLayout(b.view);
  if (!x || !y || x->base != y->base || !stable(x->base, backedge))
    return false;
  auto left = span(a, *x), right = span(b, *y);
  return left && right && separate(*left, *right);
}

OutputDelivery delivery(const PlacedRegion &owned, const PlacedRegion &read,
                        Operation *backedge) {
  if (owned.node == read.node || disjointRegions(owned, read, backedge))
    return OutputDelivery::Local;
  return read.node == 0 ? OutputDelivery::NodeZero : OutputDelivery::EveryNode;
}
} // namespace mlir::dhir
