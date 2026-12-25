#pragma once

#include "analysis/accessProof.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/ValueRange.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::affine {
class AffineForOp;
}

namespace mlir::dhir {

// Borrowed index operands. A null map denotes explicit memref indices.
struct AccessOperands {
  Value buffer;
  OperandRange indices;
  AffineMap map;
  bool writes;
};

std::optional<AccessOperands> getAccessOperands(Operation *op);

// Same displacement rule for explicit indices, affine maps and loop bounds.
std::optional<int64_t> constantIVOffset(AffineMap map, ValueRange operands,
                                        unsigned axis, Value iv);
std::optional<int64_t> accessIVOffset(Operation *op, Value buffer,
                                      unsigned axis, Value iv);

// Scalar accesses in each named memref's coordinates; predicates are ignored
// conservatively. Whole-buffer ops (e.g., memref.copy) leave `indices` empty.
struct ScalarAccess {
  Operation *op;
  Value memref;
  SmallVector<Value> indices;
  bool writes;
  bool conditional = false;
};

struct ScalarAccessSummary {
  AccessProof proof{ProofStatus::Unknown, "unsupported-scalar-effect"};
  SmallVector<ScalarAccess> accesses;
  SmallVector<Value> reads, writes;
};

// Includes the scope op itself, so single operations and nested loops share
// the same effect classification. Unsupported effects invalidate the summary.
ScalarAccessSummary summarizeScfAccesses(Operation *scope);

ScalarAccessSummary
summarizeScalarAccesses(Operation *scope,
                        llvm::function_ref<bool(Operation *)> supportedRegion);

// Proves two accesses to the same memref are disjoint across iterations of iv
// via a shared injective or residue-disjoint coordinate. Callers verify layout
// injectivity.
AccessProof disjointIterationSlices(ValueRange lhs, ValueRange rhs, Value iv);

// Checks whether source in an earlier iteration can constrain target in a later
// iteration of loop. Failure never implies independence.
AccessProof noForwardDependence(Operation *source, Operation *target,
                                affine::AffineForOp loop,
                                AliasAnalysis &aliases);

} // namespace mlir::dhir
