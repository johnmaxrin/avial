#pragma once

#include "includes/dhirOps.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/OpDefinition.h"

#include <optional>

namespace mlir {
namespace dhir {

// After a replicated loop, each node has only the rows it computed: it owns
// them. What must be sent depends on whatever uses the output later, and is, of
// these, the least that suffices:
//   - nothing, if each node uses only rows it owns;
//   - the rows a node uses that others own, such as the rows next to its own
//     that a stencil reads (its halo): RowMessage;
//   - all rows to node 0, which has the results when the program returns;
//   - all rows to every node, if something may use any of them there.
// The rows sent to node 0 can wait until after a time loop if nothing in the
// loop needs them there.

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

// Node `from` owns the rows [start, end) of a buffer and node `to` uses them.
// Nodes are indices into the cluster's devices.
struct RowMessage {
  int from, to;
  int64_t start, end;
};

// Which nodes need what a replicated loop wrote to one of its outputs.
struct OutputNeeds {
  // Every node needs all rows, or else node 0 does, or neither.
  bool everyNode = false;
  bool nodeZero = true;
  // The above holds only after the time loop around the replicate; in the loop,
  // `messages` are enough.
  bool afterLoop = false;
  // What nodes need right after the replicate; empty if they get all rows then.
  SmallVector<RowMessage> messages;
};

// Finds them for `out`, one of the `writes` of `producer`. The iterations are
// divided over `devices`.
OutputNeeds getOutputNeeds(ReplicateOp producer, Value out,
                           ArrayRef<TargetDeviceSpecAttr> devices);

} // namespace dhir
} // namespace mlir
