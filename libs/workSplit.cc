#include "includes/workSplit.h"
#include "includes/clusterConfig.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

FailureOr<SmallVector<DeviceChunk>>
computeCostBasedChunks(Operation *anchor,
                       ArrayRef<TargetDeviceSpecAttr> devices, int64_t lb,
                       int64_t ub, int64_t step) {
  if (devices.empty()) {
    anchor->emitError("no target devices to partition over");
    return failure();
  }
  if (step <= 0) {
    anchor->emitError("cannot partition a loop whose step is not positive");
    return failure();
  }
  if (ub <= lb) {
    anchor->emitError("cannot partition an empty iteration range");
    return failure();
  }
  int64_t total = llvm::divideCeil(ub - lb, step);

  const size_t n = devices.size();
  SmallVector<double> costs, weights;
  double weightSum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double cost = 1.0;
    if (auto costAttr =
            dyn_cast_or_null<FloatAttr>(getDeviceAttribute(devices[i], "cost")))
      cost = costAttr.getValueAsDouble();
    if (!(cost > 0.0)) {
      anchor->emitError("device cost must be > 0");
      return failure();
    }
    costs.push_back(cost);
    weights.push_back(1.0 / cost);
    weightSum += 1.0 / cost;
  }

  // Largest-remainder apportionment: each device gets the whole part of its
  // share of the iterations, and the iterations left over go one each to the
  // devices with the largest fractional parts (on a tie, the cheaper device,
  // then the earlier one). So a device never gets an iteration that a device
  // with a larger claim to it does not.
  SmallVector<int64_t> sizes;
  SmallVector<double> fractions;
  int64_t assigned = 0;
  for (size_t i = 0; i < n; ++i) {
    double share = (weights[i] / weightSum) * static_cast<double>(total);
    int64_t c = static_cast<int64_t>(share);
    sizes.push_back(c);
    fractions.push_back(share - static_cast<double>(c));
    assigned += c;
  }
  auto order = llvm::to_vector(llvm::seq<size_t>(0, n));
  llvm::stable_sort(order, [&](size_t a, size_t b) {
    if (fractions[a] != fractions[b])
      return fractions[a] > fractions[b];
    return costs[a] < costs[b];
  });
  // Each whole part is less than one iteration short of its share.
  int64_t remainder = total - assigned;
  assert(remainder >= 0 && remainder <= static_cast<int64_t>(n) &&
         "at most one iteration is left over per device");
  for (int64_t i = 0; i < remainder; ++i)
    sizes[order[i]]++;

  SmallVector<DeviceChunk> chunks;
  int64_t cur = lb;
  for (size_t i = 0; i < n; ++i) {
    if (sizes[i] <= 0)
      continue;
    int64_t next = cur + sizes[i] * step;
    chunks.push_back({cur, next, devices[i], static_cast<int>(i)});
    cur = next;
  }
  chunks.back().end = lb + (total - 1) * step + 1;
  return chunks;
}
