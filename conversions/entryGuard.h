#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::dhir {
enum class AliasDecision { Independent, Guarded, Unsupported };

// Preserve the original source in the fallback before replacing a loop or
// structured op with distributed tasks. Only the guarded arm may use the
// checked entry descriptors as evidence of storage separation. Include the
// pairs needed by earlier reordering independently of the selected outputs.
AliasDecision
guardArgumentAliases(Operation *scope, bool requireLayoutGuard,
                     func::FuncOp original = {},
                     ArrayRef<Value> splitOutputs = {},
                     ArrayRef<std::pair<Value, Value>> requiredPairs = {});
} // namespace mlir::dhir
