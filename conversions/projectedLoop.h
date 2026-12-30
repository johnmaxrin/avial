#pragma once

#include "analysis/kernelPlacement.h"

namespace mlir::dhir {

LogicalResult materializeProjectedLoop(const KernelPlacement &tiles,
                                       ArrayRef<TargetDeviceSpecAttr> devices,
                                       int64_t repId, RewriterBase &rw);

} // namespace mlir::dhir
