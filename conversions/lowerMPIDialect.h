// Declares dhir-convert-mpi-to-llvm; see its description in dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_LOWERMPIDIALECTTOLLVMPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir
