#pragma once

#include "includes/dhirOps.h"

namespace mlir::dhir {
// Endpoints are in logical coordinates. Only a slice has already applied
// the start offset. Private reductions have no transport interval.
struct ShardRegion {
  Value logical, written;
  int64_t axis;
  OpFoldResult start, end;
  bool sliced() const { return axis >= 0 && logical != written; }
};

// Requires the task's operand segments and partition axes to be well formed.
FailureOr<ShardRegion> getShardRegion(TaskOp task, unsigned output);
} // namespace mlir::dhir
