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

// Replaces `op`, which has one block and returns no values, by a dhir.schedule
// that holds its body.
inline void convertFuncToSchedule(mlir::func::FuncOp op,
                                  RewriterBase &rewriter) {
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
  if (auto ret = mlir::dyn_cast<func::ReturnOp>(funcBlock.getTerminator()))
    rewriter.eraseOp(ret);
  rewriter.mergeBlocks(&funcBlock, &schBlock, schBlock.getArguments());
  rewriter.setInsertionPointToEnd(&schBlock);
  rewriter.create<mlir::dhir::YieldOp>(rewriter.getUnknownLoc());
  rewriter.eraseOp(op);
}

namespace mlir {
namespace dhir {
#define GEN_PASS_DEF_CONVERTSTDTODHIRPASS
#include "dialect/Passes.h.inc"

struct ConvertStdToDhirPass
    : public mlir::dhir::impl::ConvertStdToDhirPassBase<ConvertStdToDhirPass> {
  using ConvertStdToDhirPassBase::ConvertStdToDhirPassBase;
  void runOnOperation() override {
    // A schedule is collective: dhir-to-mpi adds MPI calls that every rank must
    // make. So only a function that holds DHIR ops becomes one. Any other, such
    // as a helper that one rank may call, or the dealloc_helper
    // buffer-deallocation-pipeline emits, stays a plain function, as does a
    // declaration (an external function the schedules call).
    SmallVector<func::FuncOp> functions;
    getOperation().walk([&](func::FuncOp func) {
      bool hasDhirOp =
          func.walk([](Operation *op) {
                return isa_and_nonnull<dhir::DhirDialect>(op->getDialect())
                           ? WalkResult::interrupt()
                           : WalkResult::advance();
              })
              .wasInterrupted();
      if (hasDhirOp)
        functions.push_back(func);
    });

    // dhir.schedule has no results and a single block, so the values a
    // function returns, or its blocks after the first, would be silently lost.
    for (func::FuncOp func : functions) {
      bool returnsValues = func.getNumResults() != 0;
      if (!returnsValues && func.getBody().hasOneBlock())
        continue;
      InFlightDiagnostic diag = mlir::emitError(func.getLoc())
                                << "std-to-dhir cannot convert '"
                                << func.getName() << "', which ";
      if (returnsValues)
        diag << "returns values; return them through memref arguments "
                "instead (for tensors, bufferize with dhir-bufferize)";
      else
        diag << "has " << func.getBody().getBlocks().size()
             << " blocks; dhir.schedule holds a single block";
      return signalPassFailure();
    }

    IRRewriter rewriter(&getContext());
    for (func::FuncOp func : functions)
      convertFuncToSchedule(func, rewriter);
  }
};
} // namespace dhir

} // namespace mlir
