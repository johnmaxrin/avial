#pragma once

#include "analysis/arrayPartitionAnalysis.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"

namespace mlir {
namespace dhir {

// Whether an iteration of `loop` may access an element that another iteration
// writes, for the same iteration of the loops around `loop`. `accesses` are
// the loop's (collectBufferAccesses). What cannot be analysed counts as such a
// dependence. Two reads are none, and a store is also compared with itself:
// it may write one element in several iterations. Returns an access that
// takes part in a dependence, or null.
const BufferAccess *findCarriedDependence(affine::AffineForOp loop,
                                          ArrayRef<BufferAccess> accesses);

} // namespace dhir
} // namespace mlir
