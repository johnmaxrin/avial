#pragma once

#include "mlir/IR/AffineMap.h"
#include "mlir/IR/OpDefinition.h"

namespace mlir::dhir {

// Facts borrowed from one immutable revision of the source. Re-describe after
// any rewrite, including folding an index or changing the enclosing control.
struct KernelAxis {
  enum Order { Ordered, Parallel, Reduction } order = Ordered;
  Value iv;
  OpFoldResult lower, upper, step;
  bool unsignedCmp = false;
  // A dynamic shape-derived upper bound can be described without inserting
  // memref.dim. Compound bounds remain on the defining loop of iv.
  Value extentOf;
  int64_t dimension = -1;
  int64_t trips = ShapedType::kDynamic;
};

// One operand occurrence or memory effect. 'map' is in domain coordinates.
// Null leaves a conservative unknown relation. The site retains the original
// typed address expression, control path and scalar computation, including
// casts that cannot be represented with affine expressions.
struct KernelAccess {
  Operation *site;
  Value value;
  AffineMap map;
  bool reads, writes;

  // Return the unique result that projects 'axis', -1 for an invariant
  // access, or no result for an unknown or non-projected use of the axis.
  std::optional<int64_t> projection(unsigned axis) const;
};

struct KernelDescription {
  Operation *source;
  SmallVector<KernelAxis, 4> domain;
  SmallVector<KernelAccess> accesses;
  SmallVector<Value> captured;
  // Loop boundary: a read/write buffer occurs only in outputs. The complete
  // read effects remain in accesses. Structured destinations precede any
  // extra buffers modified by the scalar payload.
  SmallVector<Value> inputs, outputs;
  bool unknownEffects = false;
  bool purePayload = false;
  bool sideWrites = false;
  // Position-preserving bindings for an explicit map of scalar operands.
  unsigned operandCount = 0;
  ArrayRef<KernelAccess> operands() const {
    return ArrayRef(accesses).take_front(operandCount);
  }
};

// Accepts a structured kernel, affine.for or scf.for. No selection, cost,
// layout inference or change of iteration order is performed by the adapter.
KernelDescription describeKernel(Operation *source);

} // namespace mlir::dhir
