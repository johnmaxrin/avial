// Declares dhir-attach-gpu-target and dhir-check-libdevice; see their
// descriptions in dialect/passes.td.
#pragma once

#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_ATTACHGPUTARGETPASS
#define GEN_PASS_DECL_CHECKLIBDEVICEPASS
#include "dialect/Passes.h.inc"

} // namespace dhir
} // namespace mlir
