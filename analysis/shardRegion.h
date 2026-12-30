#pragma once

#include "analysis/arrayPartitionAnalysis.h"
#include "includes/dhirOps.h"

namespace mlir::dhir {
// Endpoints are in logical coordinates. Only a slice has already applied
// the start offset. Private reductions have no transport interval.
struct ShardRegion {
  Value logical, written;
  int64_t axis;
  OpFoldResult start, end;
  // A whole binding has no owner interval, even if it is a clamped view.
  static constexpr int64_t Whole = -2;
  bool whole() const { return axis == Whole; }
  bool reduction() const { return axis == -1; }
  bool sliced() const { return axis >= 0 && logical != written; }
};

// Map a task block argument to its operand. Captures keep their SSA identity.
Value resolveTaskOperand(TaskOp task, Value mem);

// Return the operation whose completion establishes this store covered
// every cell, or null. The caller checks the payload and interfering effects.
Operation *fullStoreDomain(Operation *store);

bool matchesShardSlice(const ShardRegion &region, Value view);

// These queries require a verified region, including a matching slab for
// sliced outputs. A whole operand alone does not establish containment.
bool shardOwnsView(const ShardRegion &region, Value view);
bool shardOwnsRead(const ShardRegion &region, TaskOp task,
                   const BufferAccess &access, Value view);

// Prove the coordinate relative to this task's owner. A non-base view must
// already have been proved equal to the owned slice by the caller.
// Only contiguous groups with all cuts checked before execution may supply
// their final endpoint as an enclosing bound for narrow arithmetic.
FailureOr<int64_t> getShardDisplacement(Operation *access,
                                        const ShardRegion &region, Value view,
                                        OpFoldResult checkedDomainEnd = {});

// Verified on the same task body. Discard both snapshots together on rewrite.
using ShardRegions = DenseMap<Operation *, SmallVector<ShardRegion>>;
using ShardAccesses = DenseMap<Operation *, SmallVector<BufferAccess>>;

// Check the complete effect inventory, including captures, in one walk.
LogicalResult
verifyShardWriters(TaskOp task, ArrayRef<ShardRegion> regions,
                   SmallVectorImpl<BufferAccess> *inventory = nullptr);

// Normalize the existing four operand segments without changing the IR.
// Never take a direct task's logical destination from actualBuffer.
LogicalResult importTaskRegions(TaskOp task, ShardRegions &regions,
                                ShardAccesses &accesses);

// Requires the task's operand segments and partition axes to be well formed.
FailureOr<ShardRegion> getShardRegion(TaskOp task, unsigned output);
} // namespace mlir::dhir
