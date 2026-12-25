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

// Map a task block argument to its operand. Captures keep their SSA identity.
Value resolveTaskOperand(TaskOp task, Value mem);

bool matchesShardSlice(const ShardRegion &region, Value view);

// Prove the coordinate relative to this task's owner. A non-base view must
// already have been proved equal to the owned slice by the caller.
// Only contiguous groups with all cuts checked before execution may supply
// their final endpoint as an enclosing bound for narrow arithmetic.
FailureOr<int64_t> getShardDisplacement(Operation *access,
                                        const ShardRegion &region, Value view,
                                        OpFoldResult checkedDomainEnd = {});

struct BufferAccess;
// Check the complete effect inventory, including captures, in one walk.
LogicalResult
verifyShardWriters(TaskOp task, ArrayRef<ShardRegion> regions,
                   SmallVectorImpl<BufferAccess> *inventory = nullptr);

// Requires the task's operand segments and partition axes to be well formed.
FailureOr<ShardRegion> getShardRegion(TaskOp task, unsigned output);
} // namespace mlir::dhir
