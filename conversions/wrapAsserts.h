// Declares dhir-wrap-asserts; see its description in dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_WRAPASSERTSPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir
