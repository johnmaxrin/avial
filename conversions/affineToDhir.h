// Declares convert-affine-to-dhir; see dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_CONVERTAFFINETODHIRPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir
