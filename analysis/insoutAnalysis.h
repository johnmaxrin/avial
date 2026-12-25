#pragma once
// Ins/outs analysis: which memrefs an op reads (ins) and writes (outs).
// getInsandOut(op) returns every memref from outside op that an op inside it
// declares to read or write (MemoryEffectOpInterface), as far as it can be
// traced. --affine-to-dhir builds the operands of dhir.replicate/converge from
// it.

#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace dhir {

struct InsOutsAnalysis {
  // Returns the memrefs that are only read inside op (result[0]) and those that
  // are written, whether or not they are read too (result[1]), each in order of
  // first access. The order becomes the operand order of the ops built from the
  // result, so it must be deterministic.
  static llvm::SmallVector<llvm::SmallVector<mlir::Value>>
  getInsandOut(mlir::Operation *op);
};

} // namespace dhir
} // namespace mlir
