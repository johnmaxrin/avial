#include "conversions/gpuTarget.h"

#include "includes/clusterConfig.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Target/LLVM/NVVM/Utils.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"

#include <cstdlib>

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_ATTACHGPUTARGETPASS
#define GEN_PASS_DEF_CHECKLIBDEVICEPASS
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

    // The one architecture of the GPU nodes, and where it was first seen. The
    // errors are at the module's location, not on the module, which would print
    // all of it after them.
    StringRef chip;
    std::string chipPlace;
    for (TargetDeviceSpecAttr device : *devices) {
      if (!deviceHasGpus(device))
        continue;
      StringRef node =
          cast<StringAttr>(getDeviceAttribute(device, "node_id")).getValue();
      auto archs =
          dyn_cast_or_null<ArrayAttr>(getDeviceAttribute(device, "gpu_arch"));
      if (!archs)
        continue;
      for (auto [i, arch] :
           llvm::enumerate(archs.getAsValueRange<StringAttr>())) {
        // Each GPU of a node with several is a device, <node>:gpu<i>, that
        // lists the architectures of all of them.
        std::string place = ("node '" + node + "'").str();
        if (archs.size() > 1)
          place = ("GPU " + Twine(i) + " of node '" +
                   node.rsplit(":gpu").first + "'")
                      .str();
        if (!isNvidiaArch(arch)) {
          emitError(module.getLoc())
              << "GPU architecture '" << arch << "' of " << place
              << " is not an NVIDIA one (sm_<number>)";
          return signalPassFailure();
        }
        if (chip.empty()) {
          chip = arch;
          chipPlace = place;
        } else if (arch != chip) {
          emitError(module.getLoc())
              << "the GPUs of the cluster config have different "
                 "architectures ("
              << chip << " on " << chipPlace << ", " << arch << " on " << place
              << "), but a program embeds one GPU binary";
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

/// Says where gpu-module-to-binary looks for libdevice and how to change
/// that, for the error when it is not there. NVVM::getCUDAToolkitPath reads
/// the first of CUDA_ROOT, CUDA_HOME and CUDA_PATH that is set, even if it is
/// empty, else uses the LLVM build's default.
static std::string describeToolkitChoice(StringRef libdevice) {
  for (const char *name : {"CUDA_ROOT", "CUDA_HOME", "CUDA_PATH"}) {
    const char *value = std::getenv(name);
    if (!value)
      continue;
    if (*value == '\0')
      return (Twine(name) + " is set and empty, which makes " +
              "gpu-module-to-binary look for " + libdevice +
              " in the working directory, and there is none: unset " + name +
              " or set it to a CUDA toolkit")
          .str();
    return (Twine("there is no ") + libdevice + " in the CUDA toolkit " + name +
            " names (CUDA_ROOT, CUDA_HOME and CUDA_PATH are read in " +
            "that order): set " + name + " to a CUDA toolkit")
        .str();
  }
  return (Twine("there is no ") + libdevice +
          " in the LLVM build's default CUDA toolkit: set CUDA_HOME to a CUDA "
          "toolkit")
      .str();
}

struct CheckLibdevicePass : impl::CheckLibdevicePassBase<CheckLibdevicePass> {
  void runOnOperation() override {
    std::string libdevice;
    bool found = false, looked = false;
    getOperation().walk([&](gpu::GPUModuleOp gpuModule) {
      SmallVector<StringRef> calls;
      for (auto func : gpuModule.getOps<LLVM::LLVMFuncOp>())
        if (func.isExternal() && func.getName().starts_with("__nv_"))
          calls.push_back(func.getName());
      if (calls.empty())
        return;
      if (!looked) {
        SmallString<256> path(NVVM::getCUDAToolkitPath());
        llvm::sys::path::append(path, "nvvm", "libdevice", "libdevice.10.bc");
        libdevice = path.str().str();
        found = llvm::sys::fs::is_regular_file(libdevice);
        looked = true;
      }
      if (found)
        return;
      llvm::sort(calls);
      InFlightDiagnostic diag = gpuModule.emitError();
      diag << "the GPU kernels in '" << gpuModule.getName()
           << "' call libdevice math functions (";
      llvm::interleaveComma(calls, diag);
      diag << "), but " << describeToolkitChoice(libdevice);
      signalPassFailure();
    });
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
