#include "analysis/localExecution.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::dhir {
LocalExecution chooseLocalExecution(const LocalBand &band, int64_t minimumWork,
                                    bool enabled) {
  if (band.device)
    return {LocalExecution::Device, unsigned(band.parallelTrips.size())};
  if (band.reduction)
    return {LocalExecution::Workshare, unsigned(band.parallelTrips.size())};
  if (!enabled || band.parallelTrips.empty() || band.work < minimumWork)
    return {LocalExecution::Serial, 0};
  // Collapse only enough dimensions to expose useful independent work. A
  // dynamic dimension is potentially large. Preserve inner vectorizable loops.
  int64_t wanted =
      std::min<int64_t>(256, band.work / std::max<int64_t>(minimumWork / 2, 1));
  int64_t product = 1;
  unsigned count = 0;
  for (int64_t trips : band.parallelTrips) {
    ++count;
    if (trips < 0 || llvm::MulOverflow(product, trips, product) ||
        product >= wanted)
      break;
  }
  return {LocalExecution::Workshare, count};
}
} // namespace mlir::dhir
