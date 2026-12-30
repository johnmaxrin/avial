// Target parameters used by the affine cost report.
#pragma once
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::dhir {
enum ComputeClass { CC_Dram = 0, CC_Llc, CC_L1, CC_Contiguous, CC_Count };

struct MachineModel {
  double rate[CC_Count] = {0.0, 0.0, 0.0, 0.0};
  double serialRate[CC_Count] = {0.0, 0.0, 0.0, 0.0};
  double bandwidth = 0.0; ///< Memory bus streaming bandwidth (B, in bytes/sec)
  double startup = 0.0;   ///< Kernel launch base latency (c)
  double firstEntry =
      0.0; ///< Initial OpenMP thread team allocation penalty (h_first)
  double entry = 0.0; ///< Subsequent parallel region synchronization and entry
                      ///< overhead (h)
  int64_t l1Bytes = 0;
  int64_t llcBytes = 0;
  int64_t memoryBytes = 0;
  int threads = 0;

  /// Uncalibrated architectures reflect zero throughput; this guard prevents
  /// division-by-zero errors and keeps profiling in metrics-only mode.
  bool calibrated() const {
    for (unsigned cls = 0; cls < CC_Count; ++cls)
      if (rate[cls] <= 0.0)
        return false;
    return bandwidth > 0.0;
  }
  /// Defaults to the team execution rate if single-threaded measurements are
  /// unavailable, providing a lower bound on serial latency without assuming
  /// artificial scaling models.
  double singleThreadRate(unsigned cls) const {
    return serialRate[cls] > 0.0 ? serialRate[cls] : rate[cls];
  }
};

int64_t detectHostL1DataCacheBytes();
int64_t detectHostLastLevelCacheBytes();
void reportOMPCost(func::FuncOp func, const MachineModel &machine,
                   raw_ostream &os);
} // namespace mlir::dhir
