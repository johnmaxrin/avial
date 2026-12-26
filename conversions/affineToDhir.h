// Declares convert-affine-to-dhir; see dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
class ModuleOp;
namespace dhir {
struct KernelPolicy;
// Omit the loop preparation callback for the mapped-only standalone pass.
using PrepareBands = llvm::function_ref<LogicalResult(ModuleOp)>;
LogicalResult selectSourceKernels(ModuleOp module, const KernelPolicy &policy,
                                  PrepareBands prepare = nullptr,
                                  bool printBands = false);

#define GEN_PASS_DECL_CONVERTAFFINETODHIRPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir
