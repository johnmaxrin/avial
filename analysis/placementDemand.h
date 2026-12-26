#pragma once

#include "includes/outputDelivery.h"
#include "mlir/IR/OpDefinition.h"

namespace mlir::dhir {

// The logical node uses [begin,end) on one axis of view, with all other
// dimensions intact. A negative axis means the entire *view*. In particular
// use that form for an already sliced operand to avoid adding its origin twice.
struct PlacedRegion {
  Value view;
  int64_t axis = -1;
  OpFoldResult begin = {}, end = {};
  unsigned node = 0;
};

// Inputs are checked, in-bounds footprints, with a common logical coordinate
// system on all participating nodes. No alias assumption follows from unequal
// SSA names. On a backedge only invariant origins and endpoints may be used.
bool disjointRegions(const PlacedRegion &a, const PlacedRegion &b,
                     Operation *backedge = nullptr);

// One possible reaching producer and one reader. Join these requirements
// across all readers and explicit floors before choosing a transfer. Precedence
// edges are still required for overlapping local accesses.
OutputDelivery delivery(const PlacedRegion &owned, const PlacedRegion &read,
                        Operation *backedge = nullptr);

} // namespace mlir::dhir
