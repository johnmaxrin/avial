#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::dhir {
enum class AliasDecision { Independent, Guarded, Unsupported };

// Preserve the original source in the fallback before replacing a loop or
// structured op with distributed tasks. Only the guarded arm may use the
// checked entry descriptors as evidence of storage separation.
AliasDecision guardArgumentAliases(func::FuncOp func, bool requireLayoutGuard,
                                   func::FuncOp original = {},
                                   ArrayRef<Value> splitOutputs = {});
} // namespace mlir::dhir
