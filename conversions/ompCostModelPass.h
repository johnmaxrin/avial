#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir::dhir {
#define GEN_PASS_DECL_OMPCOSTMODELREPORTPASS
#include "dialect/Passes.h.inc"
} // namespace mlir::dhir
