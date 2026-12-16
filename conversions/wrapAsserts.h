// Declares dhir-wrap-asserts; see its description in dialect/passes.td.
#pragma once

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_WRAPASSERTSPASS
#include "dialect/Passes.h.inc"

/// Moves `op` into a new scf.execute_region in its place, whose region may
/// have several blocks (what lowering the assert needs) and which has no
/// memory effects of its own.
void wrapAssertInExecuteRegion(cf::AssertOp op);

} // namespace dhir
} // namespace mlir
