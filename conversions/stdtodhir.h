#pragma once
#include "mlir/Pass/PassManager.h"
#include "mlir/IR/PatternMatch.h"

#include "includes/dhirDialect.h"
#include "includes/dhirTypes.h"

#include "mlir/Transforms/DialectConversion.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/Passes.h"

#include "llvm/Support/Casting.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"

#include "includes/utils.h"

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/Builders.h"

#include "mlir/Conversion/Passes.h"

#include <string>

using namespace mlir;
using namespace dhir;

struct ConvertToDhir : public OpConversionPattern<mlir::func::FuncOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Replace this with scheduleOp.
    auto args = op.getArguments();
    int idx = 0;
    SmallVector<mlir::Attribute, 4> argsAttr;

    mlir::Region &oldRegion = op.getBody();

    mlir::IRMapping mapping;

    mlir::StringAttr schName = rewriter.getStringAttr(op.getName());

    for (auto arg : args) {
      std::string nameStr = "arg" + std::to_string(idx);
      mlir::NamedAttribute nameAttr =
          rewriter.getNamedAttr("name", rewriter.getStringAttr(nameStr));
      mlir::NamedAttribute typeAttr =
          rewriter.getNamedAttr("type", mlir::TypeAttr::get(arg.getType()));
      mlir::DictionaryAttr dictAttr =
          rewriter.getDictionaryAttr({nameAttr, typeAttr});
      argsAttr.push_back(dictAttr);

      ++idx;
    }
    mlir::ArrayAttr insAttr = rewriter.getArrayAttr(argsAttr);

    rewriter.setInsertionPoint(op);
    auto schOp = rewriter.create<dhir::ScheduleOp>(
        op.getLoc(), insAttr, rewriter.getStringAttr(op.getName()));

    for (const auto &arg :
         llvm::enumerate(op.getRegion().getBlocks().front().getArguments())) {
      mapping.map(
          arg.value(),
          schOp.getRegion().getBlocks().front().getArgument(arg.index()));
    }

    rewriter.setInsertionPointToStart(
        &schOp.getBodyRegion().getBlocks().front());

    Block &funcBlock = op.getBody().front();
    Block &schBlock = schOp.getBodyRegion().front();

    for (Operation &innerop : funcBlock.getOperations()) {

      if (mlir::isa<mlir::func::ReturnOp>(innerop))
        continue;

      if (innerop.hasAttr("task")) {
        // Create the taskOp
        auto archAttr = rewriter.getStringAttr("arch");
        auto archVal = rewriter.getStringAttr("sm_61");
        auto entry1 = mlir::DataLayoutEntryAttr::get(archAttr, archVal);
        auto targetDlti =
            mlir::TargetDeviceSpecAttr::get(innerop.getContext(), {entry1});
        auto taskOp = rewriter.create<dhir::TaskOp>(
            innerop.getLoc(), dhir::TaskRefType::get(rewriter.getContext()),
            targetDlti, mlir::ValueRange{}, mlir::DenseI64ArrayAttr{},
            mlir::ValueRange{}, mlir::DenseI64ArrayAttr{}, mlir::ValueRange{});

        rewriter.setInsertionPointToStart(
            &taskOp.getBodyRegion().getBlocks().front());

        innerop.removeAttr("task");
        Operation *cloned = rewriter.clone(innerop, mapping);
        rewriter.create<mlir::dhir::YieldOp>(rewriter.getUnknownLoc());
      } else
        Operation *cloned = rewriter.clone(innerop, mapping);

      rewriter.setInsertionPointToEnd(
          &schOp.getBodyRegion().getBlocks().front());
    }

    rewriter.setInsertionPointToEnd(&schOp.getBodyRegion().getBlocks().front());
    rewriter.create<mlir::dhir::YieldOp>(rewriter.getUnknownLoc());

    rewriter.eraseOp(op);
    return success();
  }
};

namespace mlir {
namespace dhir {
#define GEN_PASS_DEF_CONVERTSTDTODHIRPASS
#include "dialect/Passes.h.inc"

struct ConvertStdToDhirPass
    : public mlir::dhir::impl::ConvertStdToDhirPassBase<ConvertStdToDhirPass> {
  using ConvertStdToDhirPassBase::ConvertStdToDhirPassBase;
  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();
    ModuleOp module = getOperation();

    // A function the module calls that holds no DHIR work (no task, no dhir
    // op), such as the dealloc_helper buffer-deallocation-pipeline emits,
    // stays a plain function that each rank calls.
    llvm::DenseSet<StringAttr> callees;
    module.walk([&](func::CallOp call) {
      callees.insert(call.getCalleeAttr().getAttr());
    });
    auto isHelper = [&](func::FuncOp func) {
      if (!callees.contains(func.getSymNameAttr()))
        return false;
      return !func.walk([](Operation *op) {
                    return op->hasAttr("task") ||
                                   isa<dhir::DhirDialect>(op->getDialect())
                               ? WalkResult::interrupt()
                               : WalkResult::advance();
                  })
                  .wasInterrupted();
    };

    // dhir.schedule has no results and a single block, so the values a
    // function returns, or its blocks after the first, would be silently lost.
    // Declarations and helpers are left as they are.
    WalkResult unsupported = module.walk([&](func::FuncOp func) {
      if (func.isDeclaration())
        return WalkResult::advance();
      bool returnsValues = func.getNumResults() != 0;
      if ((!returnsValues && func.getBody().hasOneBlock()) || isHelper(func))
        return WalkResult::advance();
      InFlightDiagnostic diag = mlir::emitError(func.getLoc())
                                << "std-to-dhir cannot convert '"
                                << func.getName() << "', which ";
      if (returnsValues)
        diag << "returns values; return them through memref arguments "
                "instead (for tensors, bufferize with dhir-bufferize)";
      else
        diag << "has " << func.getBody().getBlocks().size()
             << " blocks; dhir.schedule holds a single block";
      return WalkResult::interrupt();
    });
    if (unsupported.wasInterrupted())
      return signalPassFailure();

    ConversionTarget target(getContext());
    // A declaration (an external function the schedules call) has no body to
    // schedule, and a helper is left as it is.
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp func) {
      return func.isDeclaration() || isHelper(func);
    });

    target.addLegalDialect<dhir::DhirDialect>();
    target.markUnknownOpDynamicallyLegal([](Operation *op) { return true; });

    RewritePatternSet patterns(context);

    patterns.add<ConvertToDhir>(context);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace dhir

} // namespace mlir
