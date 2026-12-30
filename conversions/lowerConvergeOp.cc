#include "conversions/lowerConvergeOp.h"

#include "analysis/scheduleControl.h"
#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_LOWERCONVERGEOPPASS
#include "dialect/Passes.h.inc"

namespace {

struct ConvertConvergeOp : public OpConversionPattern<mlir::dhir::ConvergeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::dhir::ConvergeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Block &body = op.getBodyRegion().front();
    if (op->hasAttr("dhir.observe_exit")) {
      // Use the declared destinations after the complete body. This keeps
      // ordered writes, branches, loop exits and repeated writes in program
      // order even when a checkpoint has renumbered or removed task IDs.
      auto mask = op->getAttrOfType<DenseBoolArrayAttr>("dhir.observe_exit");
      SmallVector<Value> observed;
      for (auto [i, value] : llvm::enumerate(adaptor.getWrites()))
        if (!mask || mask[i])
          observed.push_back(value);
      if (!observed.empty()) {
        rewriter.setInsertionPoint(body.getTerminator());
        rewriter.create<ObserveOp>(op.getLoc(), observed);
      }
    } else {
      importLegacyConvergence(op, rewriter);
    }
    rewriter.eraseOp(body.getTerminator());
    rewriter.inlineBlockBefore(&body, op);
    rewriter.eraseOp(op);
    return success();
  }

  // Only an explicit legacy checkpoint promises highest-ID publication.
  static void importLegacyConvergence(ConvergeOp op,
                                      ConversionPatternRewriter &rewriter) {
    SmallVector<TaskOp> finalTasks;
    int64_t last = -1;
    op.getBodyRegion().walk([&](TaskOp task) {
      auto id = task->getAttrOfType<IntegerAttr>("repId");
      if (!id || id.getInt() < 0 || id.getInt() < last)
        return;
      if (id.getInt() > last) {
        last = id.getInt();
        finalTasks.clear();
      }
      if (!task.getOutputPartitionDimsAttr() ||
          !nearestEnclosingSerialLoop(task))
        finalTasks.push_back(task);
    });
    for (TaskOp task : finalTasks)
      rewriter.modifyOpInPlace(
          task, [&] { task.setNeedBroadcastAttr(rewriter.getBoolAttr(true)); });
  }
};

struct LowerConvergeOpPass
    : public mlir::dhir::impl::LowerConvergeOpPassBase<LowerConvergeOpPass> {
  using LowerConvergeOpPassBase::LowerConvergeOpPassBase;

  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();
    ModuleOp module = getOperation();

    ConversionTarget targetReplicateOp(getContext());
    targetReplicateOp.addLegalDialect<mlir::arith::ArithDialect>();
    targetReplicateOp.addLegalDialect<mlir::scf::SCFDialect>();
    targetReplicateOp.addLegalDialect<mlir::affine::AffineDialect>();
    targetReplicateOp.addLegalOp<mlir::dhir::TaskOp, mlir::dhir::ObserveOp>();
    targetReplicateOp.addLegalOp<mlir::dhir::YieldOp>();
    targetReplicateOp.addLegalOp<mlir::dhir::ScheduleOp>();
    targetReplicateOp.addLegalDialect<mlir::memref::MemRefDialect>();

    // Mark ConvergeOp as illegal - it should be removed
    targetReplicateOp.addIllegalOp<mlir::dhir::ConvergeOp>();

    RewritePatternSet dhirpatterns(context);
    dhirpatterns.add<ConvertConvergeOp>(context);

    if (failed(applyPartialConversion(module, targetReplicateOp,
                                      std::move(dhirpatterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
