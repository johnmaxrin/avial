#pragma once

#include "mlir/IR/BuiltinOps.h"

namespace mlir::dhir {
void materializeLocalHistograms(ModuleOp module, int64_t minimumWork);
} // namespace mlir::dhir
