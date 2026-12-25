// Passes that attach the cluster topology to a module, and that remove the
// MPI implementation's DLTI entry once the MPI lowering has used it.
#pragma once

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DECL_ATTACHTOPOLOGYPASS
#define GEN_PASS_DECL_STRIPMPIIMPLEMENTATIONPASS
#include "dialect/Passes.h.inc"

/// The DLTI key on the module that selects the MPI ABI the MPI lowering emits.
inline constexpr llvm::StringLiteral kMpiImplementationKey =
    "MPI:Implementation";

/// Maps an mpi-impl spelling (dhir-attach-topology's option and the original
/// interface's --mpi-impl) to the kMpiImplementationKey value.
inline FailureOr<StringRef> parseMpiImplementation(StringRef name) {
  if (name == "openmpi")
    return StringRef("OpenMPI");
  if (name == "mpich")
    return StringRef("MPICH");
  return failure();
}

} // namespace dhir
} // namespace mlir
