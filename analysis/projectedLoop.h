#pragma once

#include "analysis/kernelDescription.h"

namespace mlir::dhir {

// An explicit rectangular iteration space with independent output coordinates.
// All reads and stores use the candidate's domain, including ordered inner IVs.
// Failure leaves the source and its ordinary loop recipes unchanged.
std::optional<KernelDescription> describeProjectedLoop(Operation *root);

} // namespace mlir::dhir
