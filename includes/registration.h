#pragma once

namespace mlir {
class DialectRegistry;

namespace dhir {

/// Registers every upstream dialect and DHIR's, every upstream extension but
/// MPI's ConvertToLLVM interface (see registration.cc), and the NVVM target and
/// LLVM IR translations that gpu-module-to-binary needs.
void registerDialectsAndExtensions(DialectRegistry &registry);

} // namespace dhir
} // namespace mlir
