#include "conversions/lowerConvergeOp.h"

#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

#include <algorithm>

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
    // Collect all TaskOps in the ConvergeOp's body
    llvm::SmallVector<mlir::dhir::TaskOp> allTasks;

    op.getBodyRegion().walk(
        [&](mlir::dhir::TaskOp taskOp) { allTasks.push_back(taskOp); });

    // Find the highest repId among all tasks
    int64_t maxRepId = -1;
    for (auto taskOp : allTasks)
      if (auto repIdAttr = taskOp->getAttrOfType<mlir::IntegerAttr>("repId"))
        maxRepId = std::max(maxRepId, repIdAttr.getInt());

    // Set needBroadcast to true on all tasks with the highest repId
    if (maxRepId >= 0) {
      for (auto taskOp : allTasks) {
        auto repIdAttr = taskOp->getAttrOfType<mlir::IntegerAttr>("repId");
        if (repIdAttr && repIdAttr.getInt() == maxRepId) {
          if (taskOp->hasAttr("outputPartitionDims"))
            taskOp->setAttr("dhir.refreshHint", rewriter.getUnitAttr());
          else
            taskOp->setAttr("needBroadcast", rewriter.getBoolAttr(true));
        }
      }
    }

    // Inline the ConvergeOp's body operations into the parent block
    Block *convergeBlock = &op.getBodyRegion().front();
    Block *parentBlock = op->getBlock();

    // Get the terminator (YieldOp) from the ConvergeOp's block
    Operation *terminator = convergeBlock->getTerminator();

    // Move all operations except the terminator before the ConvergeOp
    rewriter.setInsertionPoint(op);
    auto &operations = convergeBlock->getOperations();
    while (!operations.empty() && &operations.front() != terminator) {
      Operation *opToMove = &operations.front();
      opToMove->moveBefore(op);
    }

    // Erase the ConvergeOp
    rewriter.eraseOp(op);

    return success();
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
    targetReplicateOp.addLegalOp<mlir::dhir::TaskOp>();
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
