#include "includes/workSplit.h"
#include "includes/clusterConfig.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>

using namespace mlir;

namespace {
using Wide = unsigned __int128;

// Normalize the fastest device to 2^63. Even an extremely small positive cost
// has a finite weight. Rounding costs can affect placement, but every cut and
// remainder thereafter is exact in this representation. With i32 device IDs,
// the sum needs at most 94 bits and weight * tripCount at most 127.
struct PartitionSpec {
  SmallVector<uint64_t> values;
  Wide sum = 0;
  unsigned indexWidth;
};

FailureOr<PartitionSpec>
getPartitionSpec(Operation *anchor, ArrayRef<TargetDeviceSpecAttr> devices,
                 int64_t step) {
  if (devices.empty())
    return anchor->emitError("no target devices to partition over");
  if (devices.size() > INT32_MAX)
    return anchor->emitError("too many devices for i32 device IDs");
  auto width = DataLayout::closest(anchor)
                   .getTypeSizeInBits(IndexType::get(anchor->getContext()))
                   .getFixedValue();
  if (!width || width > 64)
    return anchor->emitError("unsupported index width for partitioning");
  if (step <= 0)
    return anchor->emitError(
        "cannot partition a loop whose step is not positive");
  if (!llvm::isIntN(width, step))
    return anchor->emitError("partition step does not fit the target index");

  SmallVector<double> costs;
  for (auto device : devices) {
    auto attr = dyn_cast_or_null<FloatAttr>(getDeviceAttribute(device, "cost"));
    double cost = attr ? attr.getValueAsDouble() : 1.0;
    if (!(cost > 0.0) || !std::isfinite(cost))
      return anchor->emitError("device cost must be finite and > 0");
    costs.push_back(cost);
  }
  double minimum = *llvm::min_element(costs);
  PartitionSpec weights;
  weights.indexWidth = width;
  for (double cost : costs) {
    uint64_t weight = std::round(std::ldexp(minimum / cost, 63));
    weights.values.push_back(weight);
    weights.sum += weight;
  }
  return weights;
}
} // namespace

FailureOr<SmallVector<DeviceChunk>>
computeCostBasedChunks(Operation *anchor,
                       ArrayRef<TargetDeviceSpecAttr> devices, int64_t lb,
                       int64_t ub, int64_t step) {
  auto weights = getPartitionSpec(anchor, devices, step);
  if (failed(weights))
    return failure();
  if (!llvm::isIntN(weights->indexWidth, lb) ||
      !llvm::isIntN(weights->indexWidth, ub))
    return anchor->emitError("partition bounds do not fit the target index");
  if (ub <= lb)
    return anchor->emitError("cannot partition an empty iteration range");
  const uint64_t length = uint64_t(ub) - uint64_t(lb);
  const uint64_t total = 1 + (length - 1) / step;

  // Largest-remainder apportionment. The sum of fractional shares is an
  // integer less than the device count, even for trips beyond double precision.
  SmallVector<uint64_t> sizes;
  SmallVector<Wide> fractions;
  uint64_t remaining = total;
  for (uint64_t weight : weights->values) {
    Wide scaled = Wide(weight) * total;
    sizes.push_back(scaled / weights->sum);
    fractions.push_back(scaled % weights->sum);
    remaining -= sizes.back();
  }
  auto order = llvm::to_vector(llvm::seq<size_t>(0, devices.size()));
  llvm::stable_sort(order, [&](size_t a, size_t b) {
    if (fractions[a] != fractions[b])
      return fractions[a] > fractions[b];
    return weights->values[a] > weights->values[b];
  });
  for (size_t i = 0; i < remaining; ++i)
    ++sizes[order[i]];

  // The step past the last IV need not be a representable endpoint. Compute
  // the exclusive end from the last *executed* IV, including for sparse rows.
  SmallVector<DeviceChunk> chunks;
  uint64_t ordinal = 0;
  int64_t start = lb;
  for (auto [i, count] : llvm::enumerate(sizes)) {
    if (!count)
      continue;
    ordinal += count;
    bool last = ordinal == total;
    int64_t end = lb + __int128(ordinal - last) * step + last;
    chunks.push_back({start, end, devices[i], static_cast<int>(i)});
    start = end;
  }
  return chunks;
}

PartitionRecipe getPartitionRecipe(Operation *replicate) {
  if (replicate->hasAttr("dhir.node_zero"))
    return PartitionRecipe::NodeZero;
  if (replicate->hasAttr("dhir.partition_axes") ||
      replicate->hasAttr("dhir.cpu_shard"))
    return PartitionRecipe::Axes;
  return PartitionRecipe::Rows;
}

PartitionRounding getPartitionRounding(Operation *replicate) {
  return getPartitionRecipe(replicate) == PartitionRecipe::Axes
             ? PartitionRounding::Floor
             : PartitionRounding::Nearest;
}

FailureOr<SmallVector<Value>>
emitPartitionCuts(OpBuilder &b, Operation *anchor,
                  ArrayRef<TargetDeviceSpecAttr> devices, Value lb, Value ub,
                  int64_t step, PartitionRounding rounding) {
  auto weights = getPartitionSpec(anchor, devices, step);
  if (failed(weights))
    return failure();
  if (!lb.getType().isIndex() || !ub.getType().isIndex())
    return anchor->emitError("partition bounds must be index values");

  // Direct equal-cost ranks keep exact fractions. Otherwise both policies
  // quantize cumulative device weights to the nearest multiple of 2^-20.
  const bool nearest = rounding == PartitionRounding::Nearest;
  const bool equal = nearest && llvm::all_equal(weights->values);
  const int64_t denominator = equal ? devices.size() : 1 << 20;
  Location loc = anchor->getLoc();
  auto constant = [&](int64_t x) -> Value {
    return arith::ConstantIntOp::create(b, loc, x, 64);
  };
  // Compare signed endpoints *before* subtraction. The nonnegative distance
  // fits unsigned index, even when ub - lb would overflow signed index.
  Value end = arith::MaxSIOp::create(b, loc, ub, lb);
  Value span = arith::SubIOp::create(b, loc, end, lb);
  Value trips = arith::IndexCastUIOp::create(b, loc, b.getI64Type(), span);
  auto coordinate = [&](Value distance) -> Value {
    Value offset =
        arith::IndexCastUIOp::create(b, loc, b.getIndexType(), distance);
    return arith::AddIOp::create(b, loc, lb, offset);
  };
  Value stride, lastOrdinal;
  if (step != 1) {
    stride = constant(step);
    Value one = constant(1), zero = constant(0);
    Value empty =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, trips, zero);
    Value last = arith::SubIOp::create(
        b, loc, arith::MaxUIOp::create(b, loc, trips, one), one);
    lastOrdinal = arith::DivUIOp::create(b, loc, last, stride);
    trips = arith::SelectOp::create(
        b, loc, empty, zero, arith::AddIOp::create(b, loc, lastOrdinal, one));
    Value lastOffset = arith::MulIOp::create(b, loc, lastOrdinal, stride);
    end = arith::SelectOp::create(
        b, loc, empty, lb,
        coordinate(arith::AddIOp::create(b, loc, lastOffset, one)));
  }

  // Scale trip ordinals by p/q using (trips/q)*p + ((trips%q)*p + bias)/q.
  // For p < q <= INT32_MAX, the second numerator fits i64. The first
  // product and the final sum are both bounded by trips (unsigned i64).
  SmallVector<Value> cuts{lb};
  Value q = constant(denominator);
  Value whole = arith::DivUIOp::create(b, loc, trips, q);
  Value remainder = arith::RemUIOp::create(b, loc, trips, q);
  Wide cumulative = 0;
  for (auto [i, weight] : llvm::enumerate(weights->values)) {
    cumulative += weight;
    int64_t numerator =
        equal ? i + 1
              : (cumulative * denominator + weights->sum / 2) / weights->sum;
    if (!numerator || numerator == denominator) {
      cuts.push_back(numerator ? end : lb);
      continue;
    }
    Value p = constant(numerator);
    Value tail = arith::MulIOp::create(b, loc, remainder, p);
    if (nearest)
      tail = arith::AddIOp::create(b, loc, tail, constant(denominator / 2));
    Value ordinal =
        arith::AddIOp::create(b, loc, arith::MulIOp::create(b, loc, whole, p),
                              arith::DivUIOp::create(b, loc, tail, q));
    if (step == 1) {
      cuts.push_back(coordinate(ordinal));
      continue;
    }
    // Rounding can exhaust the work before the final rank. Emit the same
    // endpoint for every trailing empty share, without forming trips * step.
    Value finished =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, ordinal, trips);
    Value aligned = arith::MulIOp::create(
        b, loc, arith::MinUIOp::create(b, loc, ordinal, lastOrdinal), stride);
    cuts.push_back(
        arith::SelectOp::create(b, loc, finished, end, coordinate(aligned)));
  }
  return cuts;
}
