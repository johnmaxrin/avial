#include "conversions/gpuTarget.h"

#include "includes/utils.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "llvm/ADT/StringExtras.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_ATTACHGPUTARGETPASS
#include "dialect/Passes.h.inc"

namespace {

// The chip when no node lists a GPU architecture.
constexpr StringLiteral kFallbackChip = "sm_61";

static bool isNvidiaArch(StringRef arch) {
  return arch.consume_front("sm_") && !arch.empty() &&
         llvm::all_of(arch, llvm::isDigit);
}

struct AttachGpuTargetPass
    : impl::AttachGpuTargetPassBase<AttachGpuTargetPass> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<gpu::GPUModuleOp> untargeted;
    module.walk([&](gpu::GPUModuleOp gpuModule) {
      if (!gpuModule.getTargetsAttr() || gpuModule.getTargetsAttr().empty())
        untargeted.push_back(gpuModule);
    });
    if (untargeted.empty())
      return;

    FailureOr<SmallVector<TargetDeviceSpecAttr>> devices =
        getTargetDevices(module);
    if (failed(devices))
      return signalPassFailure();

    // The one architecture of the GPU nodes, and where it was first seen.
    StringRef chip, chipNode;
    for (TargetDeviceSpecAttr device : *devices) {
      if (!deviceHasGpus(device))
        continue;
      StringRef node =
          cast<StringAttr>(getDeviceAttribute(device, "node_id")).getValue();
      auto archs =
          dyn_cast_or_null<ArrayAttr>(getDeviceAttribute(device, "gpu_arch"));
      if (!archs)
        continue;
      for (auto arch : archs.getAsValueRange<StringAttr>()) {
        if (!isNvidiaArch(arch)) {
          module.emitError() << "GPU architecture '" << arch << "' of node '"
                             << node << "' is not an NVIDIA one (sm_<number>)";
          return signalPassFailure();
        }
        if (chip.empty()) {
          chip = arch;
          chipNode = node;
        } else if (arch != chip) {
          module.emitError() << "the GPUs of the cluster config have different "
                                "architectures ("
                             << chip << " on node '" << chipNode << "', "
                             << arch << " on node '" << node
                             << "'), but a program embeds one GPU binary";
          return signalPassFailure();
        }
      }
    }
    if (chip.empty())
      chip = kFallbackChip;

    auto target = NVVM::NVVMTargetAttr::get(&getContext(), /*optLevel=*/2,
                                            "nvptx64-nvidia-cuda", chip);
    for (gpu::GPUModuleOp gpuModule : untargeted)
      gpuModule.setTargetsAttr(ArrayAttr::get(&getContext(), {target}));
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
