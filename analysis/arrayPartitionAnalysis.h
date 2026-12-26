#pragma once

#include "includes/dhirOps.h"
#include "includes/workSplit.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include <optional>

// Which rows of its buffers each iteration of a loop accesses. A row is one
// index of a buffer's first dimension. When a loop is split over the nodes, a
// node sends whole rows, so it must write only rows that belong to its own
// iterations: those the loop's index alone picks.

namespace mlir {
namespace dhir {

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

// A read or write of a buffer from outside the loop (or other op) analysed.
struct BufferAccess {
  Operation *op;
  Value memref; // As `op` names it
  bool isWrite;
  bool usesRow(Value iv) const;
};

// The loop whose index is `iv`.
Operation *getLoopOf(Value iv);

// Appends the accesses of the ops nested in `root` to buffers it does not
// allocate itself. Returns the first op whose accesses cannot all be listed
// (a call, a write through a view made inside `root`, ...), or null.
Operation *collectBufferAccesses(Operation *root,
                                 SmallVectorImpl<BufferAccess> &accesses);

// Whether `dim`, nested in `root`, asks for a size that is known before `root`
// runs. dhir-lower-replicate moves such an op out of a replicated loop.
bool isSizeFromOutside(memref::DimOp dim, Operation *root);

// Whether the ops nested in `root` use `memref`, a value from outside it, only
// to load and store the row `iv` picks (and for sizes that can be taken before
// `root`), so that these rows can stand for the whole buffer.
bool usesOnlyRow(Operation *root, Value memref, Value iv);

// Check a same-buffer read against stores known to write the owner row.
// A constant read of a row outside the iteration set is also safe.
bool independentOfRowWrites(const ReplicatedLoop &loop,
                            const BufferAccess &read);

} // namespace dhir
} // namespace mlir
