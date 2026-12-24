// Declares convert-dhir-to-mpi; see its description in dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_CONVERTDHIRTOMPIPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir
