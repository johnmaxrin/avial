#pragma once

#include "mlir/Support/LogicalResult.h"

namespace mlir {
class Operation;
namespace dhir {
class ScheduleOp;

// No rank agreement may be requested until entry itself is uniform. Check
// the complete enclosing path and the candidate's iteration domain and
// descriptors.
bool hasUniformDistributionDomain(Operation *op);

// Recompute on the actual schedule before any communication is emitted.
LogicalResult verifyCollectiveControl(ScheduleOp schedule);
} // namespace dhir
} // namespace mlir
