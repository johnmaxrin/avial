#pragma once

#include "includes/dhirOps.h"

#include "mlir/IR/OpDefinition.h"

#include <optional>

namespace mlir {
namespace dhir {

// After a replicated loop, each node has only the rows it computed and node 0
// has all of them. Every node must get all of them (a broadcast) unless
// whatever uses the output later needs only the rows its own node computed.

// The loop a dhir.replicate splits over the nodes. Which rows each node gets
// may depend only on its bounds and step and on the schedule's devices, both in
// computeCostBasedChunks and in computeSharesAtRunTime: two loops that agree in
// these are taken to give each node the same rows, and a broadcast between them
// is left out.
struct ReplicatedLoop {
  Value iv;
  // Index attributes if they are constant.
  OpFoldResult lb, ub;
  int64_t step;

  bool hasConstantBounds() const {
    return isa<Attribute>(lb) && isa<Attribute>(ub);
  }
};

// Returns nothing if the step is not constant, or if a bound is neither
// constant nor an index value (as in an affine.for, where it is a map);
// lower-replicate rejects that.
std::optional<ReplicatedLoop> getReplicatedLoop(ReplicateOp op);

// The value that is the first index of a load or store of `memref`, or null if
// `op` is anything else or the index is an expression such as i + 1.
Value getRowIndex(Operation *op, Value memref);

// Whether `v` may point into one of `bases`. A value whose source cannot be
// traced (a call result, a loop's iter_arg) may point into any buffer.
bool mayAlias(Value v, ArrayRef<Value> bases);

// Whether every node needs all of what `producer` writes to `outputMemref`.
bool doesOutputNeedBroadcast(Operation *producer, Value outputMemref);

} // namespace dhir
} // namespace mlir
