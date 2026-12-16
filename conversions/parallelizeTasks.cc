#include "conversions/parallelizeTasks.h"

#include "includes/dhirOps.h"
#include "includes/utils.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_PARALLELIZETASKSPASS
#include "dialect/Passes.h.inc"

namespace {

static bool onGpuNode(TaskOp task) {
  auto target = task->getAttrOfType<TargetDeviceSpecAttr>("target");
  return target && deviceHasGpus(target);
}

struct ParallelizeTasksPass
    : impl::ParallelizeTasksPassBase<ParallelizeTasksPass> {
  void runOnOperation() override {
    SmallVector<linalg::LinalgOp> ops;
    getOperation().walk([&](linalg::LinalgOp op) {
      if (op->getParentOfType<TaskOp>())
        ops.push_back(op);
    });

    IRRewriter rewriter(&getContext());
    for (linalg::LinalgOp op : ops) {
      auto task = op->getParentOfType<TaskOp>();
      rewriter.setInsertionPoint(op);
      FailureOr<linalg::LinalgLoops> loops =
          linalg::linalgOpToParallelLoops(rewriter, op);
      if (failed(loops)) {
        op.emitOpError("cannot be lowered to parallel loops");
        return signalPassFailure();
      }
      rewriter.eraseOp(op);
      if (onGpuNode(task))
        continue;

      // Iterators (parallel, reduction, parallel) give an scf.parallel in an
      // scf.for in an scf.parallel. Keep only the outermost one parallel.
      SmallVector<scf::ParallelOp> nested;
      for (Operation *loop : *loops)
        if (auto parallel = dyn_cast<scf::ParallelOp>(loop))
          if (parallel->getParentOfType<scf::ParallelOp>())
            nested.push_back(parallel);
      for (scf::ParallelOp parallel : nested) {
        rewriter.setInsertionPoint(parallel);
        if (failed(scf::parallelForToNestedFors(rewriter, parallel))) {
          parallel.emitOpError("cannot be turned into sequential loops");
          return signalPassFailure();
        }
      }
    }
  }
};

} // namespace

} // namespace dhir
} // namespace mlir
