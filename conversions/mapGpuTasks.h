// Declares dhir-map-gpu-tasks (see dialect/passes.td) and what it does to one
// loop nest.
#pragma once

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_SELECTIVEGPUCONVERSIONPASS
#include "dialect/Passes.h.inc"

/// Tiles the outermost parallel loop nest `op` of a GPU task and maps it to
/// blocks and threads. Replaces `op`.
LogicalResult tileAndMapForGpu(scf::ParallelOp op);

} // namespace dhir
} // namespace mlir
