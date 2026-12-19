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
    // One {name, type, attrs} entry per argument (see dhir.schedule's
    // verifier); attrs are the argument's attributes, if it has any.
    SmallVector<mlir::Attribute, 4> argsAttr;
    for (auto [idx, arg] : llvm::enumerate(op.getArguments())) {
      SmallVector<NamedAttribute, 3> entry = {
          rewriter.getNamedAttr(
              "name", rewriter.getStringAttr("arg" + std::to_string(idx))),
          rewriter.getNamedAttr("type", mlir::TypeAttr::get(arg.getType()))};
      if (DictionaryAttr argAttrs = op.getArgAttrDict(idx);
          argAttrs && !argAttrs.empty())
        entry.push_back(rewriter.getNamedAttr("attrs", argAttrs));
      argsAttr.push_back(rewriter.getDictionaryAttr(entry));
    }

    // The function's other attributes (its visibility, no_inline,
    // llvm.emit_c_interface, ...), which dhir-to-mpi puts back. The name and
    // type are the schedule's own, the argument attributes are in `inputs`,
    // and a converted function has no results.
    SmallVector<NamedAttribute> funcAttrs;
    for (NamedAttribute attr : op->getAttrDictionary())
      if (attr.getName() != op.getSymNameAttrName() &&
          attr.getName() != op.getFunctionTypeAttrName() &&
          attr.getName() != op.getArgAttrsAttrName() &&
          attr.getName() != op.getResAttrsAttrName())
        funcAttrs.push_back(attr);

    rewriter.setInsertionPoint(op);
    auto schOp = rewriter.create<dhir::ScheduleOp>(
        op.getLoc(), rewriter.getArrayAttr(argsAttr),
        rewriter.getStringAttr(op.getName()));
    if (!funcAttrs.empty())
      schOp.setFuncAttrsAttr(rewriter.getDictionaryAttr(funcAttrs));

    Block &funcBlock = op.getBody().front();
    Block &schBlock = schOp.getBodyRegion().front();
    mlir::IRMapping mapping;
    mapping.map(funcBlock.getArguments(), schBlock.getArguments());

    rewriter.setInsertionPointToStart(&schBlock);
    for (Operation &innerop : funcBlock.getOperations())
      if (!mlir::isa<mlir::func::ReturnOp>(innerop))
        rewriter.clone(innerop, mapping);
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

    // A function the module refers to (by func.call, func.constant or any
    // other symbol use) that holds no DHIR op, such as the dealloc_helper
    // buffer-deallocation-pipeline emits, stays a plain function that each
    // rank calls.
    llvm::DenseSet<StringAttr> referenced;
    if (std::optional<SymbolTable::UseRange> uses =
            SymbolTable::getSymbolUses(&module.getBodyRegion()))
      for (const SymbolTable::SymbolUse &use : *uses)
        referenced.insert(use.getSymbolRef().getRootReference());
    llvm::DenseSet<Operation *> helpers;
    module.walk([&](func::FuncOp func) {
      if (!referenced.contains(func.getSymNameAttr()))
        return;
      bool hasDhirOp =
          func.walk([](Operation *op) {
                return isa_and_nonnull<dhir::DhirDialect>(op->getDialect())
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted();
      if (!hasDhirOp)
        helpers.insert(func);
    });
    auto isHelper = [&](func::FuncOp func) { return helpers.contains(func); };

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
