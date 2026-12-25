#include "conversions/topology.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/MPI/IR/MPI.h"

#include "includes/dhirDialect.h"
#include "includes/clusterConfig.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_ATTACHTOPOLOGYPASS
#define GEN_PASS_DEF_STRIPMPIIMPLEMENTATIONPASS
#include "dialect/Passes.h.inc"

/// Sets or removes kMpiImplementationKey in the module's dlti.dl_spec, keeping
/// the other entries. Fails on a dlti.dl_spec of another kind, which it cannot
/// edit.
static LogicalResult
setMpiImplementationDLTI(ModuleOp module, std::optional<StringRef> implValue) {
  MLIRContext *ctx = module.getContext();
  StringAttr keyAttr = StringAttr::get(ctx, kMpiImplementationKey);
  SmallVector<DataLayoutEntryInterface> entries;
  if (Attribute oldAttr = module->getAttr(DLTIDialect::kDataLayoutAttrName)) {
    auto oldSpec = dyn_cast<DataLayoutSpecAttr>(oldAttr);
    if (!oldSpec)
      return emitError(module.getLoc())
             << "cannot set \"" << kMpiImplementationKey << "\" in a '"
             << DLTIDialect::kDataLayoutAttrName
             << "' that is not a #dlti.dl_spec";
    for (DataLayoutEntryInterface entry : oldSpec.getEntries())
      if (entry.getKey() != DataLayoutEntryKey(keyAttr))
        entries.push_back(entry);
  }
  if (implValue)
    entries.push_back(
        DataLayoutEntryAttr::get(keyAttr, StringAttr::get(ctx, *implValue)));

  if (entries.empty())
    module->removeAttr(DLTIDialect::kDataLayoutAttrName);
  else
    module->setAttr(DLTIDialect::kDataLayoutAttrName,
                    DataLayoutSpecAttr::get(ctx, entries));
  return success();
}

namespace {

struct AttachTopologyPass
    : public impl::AttachTopologyPassBase<AttachTopologyPass> {
  using AttachTopologyPassBase::AttachTopologyPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::optional<StringRef> impl;
    if (!mpiImpl.empty()) {
      FailureOr<StringRef> parsed = parseMpiImplementation(mpiImpl);
      if (failed(parsed)) {
        emitError(module.getLoc(), "invalid mpi-impl '")
            << mpiImpl << "' (expected 'openmpi' or 'mpich')";
        return signalPassFailure();
      }
      impl = *parsed;
    }
    if (config.empty()) {
      emitError(module.getLoc(),
                "dhir-attach-topology needs a system config (config=, or "
                "dhir-opt <input> <config.json> [stage flags])");
      return signalPassFailure();
    }
    FailureOr<SystemTopology> topology =
        parseSystemConfig(config, module.getLoc());
    if (failed(topology))
      return signalPassFailure();

    attachDLTISpec(module, *topology);
    if (impl && failed(setMpiImplementationDLTI(module, impl)))
      return signalPassFailure();
  }
};

struct StripMPIImplementationPass
    : public impl::StripMPIImplementationPassBase<StripMPIImplementationPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    // The MPI lowering reads the entry, so it must have run.
    WalkResult mpiLeft = module.walk([](Operation *op) {
      if (!isa_and_nonnull<mpi::MPIDialect>(op->getDialect()))
        return WalkResult::advance();
      emitError(op->getLoc())
          << "'" << op->getName() << "' is not lowered yet: run "
          << "dhir-convert-mpi-to-llvm, which reads \"" << kMpiImplementationKey
          << "\", before dhir-strip-mpi-dlti";
      return WalkResult::interrupt();
    });
    if (mpiLeft.wasInterrupted())
      return signalPassFailure();

    // A dlti.dl_spec of another kind has no entry of ours to remove.
    if (!isa_and_nonnull<DataLayoutSpecAttr>(
            module->getAttr(DLTIDialect::kDataLayoutAttrName)))
      return;
    if (failed(setMpiImplementationDLTI(module, std::nullopt)))
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
