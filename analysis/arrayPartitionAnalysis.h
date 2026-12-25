#pragma once

#include "analysis/broadcastAnalysis.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"

// Which rows of its buffers each iteration of a loop accesses. A row is one
// index of a buffer's first dimension. When a loop is split over the nodes, a
// node sends whole rows, so it must write only rows that belong to its own
// iterations: those the loop's index alone picks.

namespace mlir {
namespace dhir {

// A read or write of a buffer from outside the loop (or other op) analysed.
struct BufferAccess {
  Operation *op;
  Value memref; // As `op` names it
  bool isWrite;
  // The first subscript of a load or store, if it is a value and not an
  // expression such as i + 1; otherwise null.
  Value row;
};

// The loop whose index is `iv`.
Operation *getLoopOf(Value iv);

// Whether `v` is defined outside `root`: neither in it nor as its argument.
bool isFromOutside(Value v, Operation *root);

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

// Whether `memref` surely has all the rows from 0 to `lastRow`, the row that
// a loop's index `iv` picks in its last iteration. A loop may run past the end
// of a buffer it accesses only under a condition; the rows of such a loop's
// last iterations can be neither sent nor copied to a GPU.
bool hasRow(Value iv, int64_t lastRow, Value memref,
            ArrayRef<BufferAccess> accesses);

// Whether an iteration of `loop`, whose bounds are constant, surely accesses an
// element that another one writes. `write` writes the row that the loop's index
// picks, which is `first` in the first iteration and `last` in the last one.
// Unlike findCarriedDependence, this also understands loops that are no longer
// affine, but it only finds dependences at the first iteration of the loops
// inside `loop`: false proves nothing.
bool surelyDepends(const ReplicatedLoop &loop, int64_t first, int64_t last,
                   const BufferAccess &write, const BufferAccess &other);

} // namespace dhir
} // namespace mlir
