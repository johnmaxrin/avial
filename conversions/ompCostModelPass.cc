#include "conversions/ompCostModelPass.h"
#include "analysis/costModel.h"
#include "includes/clusterConfig.h"
#include "includes/dhirDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include <thread>

namespace mlir::dhir {
#define GEN_PASS_DEF_OMPCOSTMODELREPORTPASS
#include "dialect/Passes.h.inc"

namespace {
// Apply only fields present in the profile. In particular a measured latency
// of zero overrides the machine default.
void applyProfile(DictionaryAttr profile, MachineModel &machine) {
  if (!profile)
    return;
  auto read = [&](StringRef key, double &value) {
    if (auto attr = profile.getAs<FloatAttr>(key))
      value = attr.getValueAsDouble();
  };
  static constexpr StringLiteral rates[] = {"R_strided", "R_llc", "R_l1",
                                            "R_contiguous"};
  for (unsigned i = 0; i < CC_Count; ++i) {
    read(rates[i], machine.rate[i]);
    read((rates[i] + "_serial").str(), machine.serialRate[i]);
  }
  read("memory_bandwidth", machine.bandwidth);
  read("overhead", machine.startup);
  read("h_parallel_entry", machine.entry);
  read("h_first_parallel_entry", machine.firstEntry);
  auto capacity = [&](StringRef key, int64_t &value) {
    if (auto v = getSignlessIntValue(profile.get(key)))
      value = *v;
  };
  capacity("l1_bytes", machine.l1Bytes);
  capacity("llc_bytes", machine.llcBytes);
  capacity("memory_bytes", machine.memoryBytes);
  if (auto value = getSignlessIntValue(profile.get("threads"));
      value && *value > 0 && *value <= INT_MAX)
    machine.threads = *value;
}

struct OMPCostModelReportPass
    : public impl::OMPCostModelReportPassBase<OMPCostModelReportPass> {
  using OMPCostModelReportPassBase::OMPCostModelReportPassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (threads < 0 || l1Bytes < 0 || llcBytes < 0) {
      module.emitError(
          "negative thread count or cache capacity in OpenMP report");
      return signalPassFailure();
    }
    MachineModel machine;
    applyProfile(module->getAttrOfType<DictionaryAttr>("dhir.machine"),
                 machine);
    // The representative is logical node zero in cluster order.
    if (auto profiles = module->getAttrOfType<ArrayAttr>("dhir.node_profiles");
        profiles && !profiles.empty())
      applyProfile(dyn_cast<DictionaryAttr>(profiles[0]), machine);
    if (threads)
      machine.threads = threads;
    if (l1Bytes)
      machine.l1Bytes = l1Bytes;
    if (llcBytes)
      machine.llcBytes = llcBytes;
    if (!machine.threads)
      machine.threads = std::max(1u, std::thread::hardware_concurrency());
    if (!machine.l1Bytes)
      machine.l1Bytes = detectHostL1DataCacheBytes();
    if (!machine.llcBytes)
      machine.llcBytes = detectHostLastLevelCacheBytes();
    for (auto func : module.getOps<func::FuncOp>())
      if (!func.isDeclaration())
        reportOMPCost(func, machine, llvm::errs());
  }
};
} // namespace
} // namespace mlir::dhir
