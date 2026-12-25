#pragma once

#include "includes/dhirOps.h"
#include "includes/workSplit.h"

#include "mlir/IR/OpDefinition.h"

#include <optional>

namespace mlir {
namespace dhir {

// After a replicated loop, each node has only the rows it computed and node 0
// has all of them. Every node must get all of them (a broadcast) unless
// whatever uses the output later needs only the rows its own node computed.

// A replicated loop's cuts depend only on bounds, step, the schedule's
// devices and (for runtime bounds) the partition rounding policy. The row
// visibility proof compares all of these before omitting a broadcast.
struct ReplicatedLoop {
  Value iv;
  // Index attributes if they are constant.
  OpFoldResult lb, ub;
  int64_t step;
  PartitionRounding rounding;

  bool hasConstantBounds() const {
    return isa<Attribute>(lb) && isa<Attribute>(ub);
  }
};

// Requires signed index iteration. Returns nothing if the step is not
// constant, or if a bound is neither constant nor an index value (as in
// an affine.for, where it is a map).
std::optional<ReplicatedLoop> getReplicatedLoop(ReplicateOp op);

// Whether `v` may point into one of `bases`. A value whose source cannot be
// traced (a call result, a loop's iter_arg) may point into any buffer.
bool mayAlias(Value v, ArrayRef<Value> bases);

// Whether every node needs all of what `producer` writes to `outputMemref`.
bool doesOutputNeedBroadcast(Operation *producer, Value outputMemref);

} // namespace dhir
} // namespace mlir
