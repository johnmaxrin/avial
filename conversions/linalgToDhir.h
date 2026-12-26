// Declares convert-linalg-to-dhir; see its description in dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
class RewriterBase;
class TargetDeviceSpecAttr;
namespace dhir {
struct KernelPlacement;
LogicalResult materializeMapped(const KernelPlacement &tiles,
                                ArrayRef<TargetDeviceSpecAttr> devices,
                                int64_t repId, RewriterBase &rw);

#define GEN_PASS_DECL_CONVERTLINALGTODHIRPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir
