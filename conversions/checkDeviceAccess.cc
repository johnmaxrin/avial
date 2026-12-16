#include "conversions/checkDeviceAccess.h"

#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_CHECKDEVICEACCESSPASS
#include "dialect/Passes.h.inc"

namespace {

static bool inDeviceCode(Operation *op) {
  return op->getParentOfType<gpu::LaunchOp>() ||
         op->getParentOfType<gpu::GPUModuleOp>();
}

// Whether `user` may use a device buffer on the host. A view of the buffer is
// followed instead (its result is pushed onto `worklist`).
static bool allowedOnHost(Operation *user, SmallVectorImpl<Value> &worklist) {
  if (isa<gpu::MemcpyOp, gpu::MemsetOp, gpu::DeallocOp, gpu::LaunchFuncOp,
          memref::DimOp>(user))
    return true;
  if (auto view = dyn_cast<ViewLikeOpInterface>(user)) {
    worklist.push_back(view->getResult(0));
    return true;
  }
  return false;
}

struct CheckDeviceAccessPass
    : impl::CheckDeviceAccessPassBase<CheckDeviceAccessPass> {
  void runOnOperation() override {
    bool sawError = false;
    getOperation().walk([&](gpu::AllocOp alloc) {
      if (inDeviceCode(alloc))
        return;
      SmallVector<Value> worklist{alloc.getMemref()};
      // An op that uses the buffer (or its views) more than once is looked
      // at once: one diagnostic, and a view's users followed once.
      SmallPtrSet<Operation *, 16> seen;
      while (!worklist.empty()) {
        Value buffer = worklist.pop_back_val();
        for (Operation *user : buffer.getUsers()) {
          if (!seen.insert(user).second)
            continue;
          if (inDeviceCode(user) || allowedOnHost(user, worklist))
            continue;
          InFlightDiagnostic diag = user->emitError();
          diag << "'" << user->getName()
               << "' uses device memory on the host; only gpu.memcpy may "
                  "copy between host and device";
          diag.attachNote(alloc.getLoc()) << "device buffer allocated here";
          sawError = true;
        }
      }
    });

    // The other direction: a kernel must only get device memory.
    getOperation().walk([&](gpu::LaunchFuncOp launch) {
      for (auto [i, operand] : llvm::enumerate(launch.getKernelOperands())) {
        if (!isa<BaseMemRefType>(operand.getType()))
          continue;
        Value base = operand;
        while (auto view = base.getDefiningOp<ViewLikeOpInterface>())
          base = view.getViewSource();
        if (base.getDefiningOp<gpu::AllocOp>())
          continue;
        launch.emitError() << "kernel operand #" << i
                           << " is not device memory (from gpu.alloc): the "
                              "kernel would read host memory";
        sawError = true;
      }
    });
    if (sawError)
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
