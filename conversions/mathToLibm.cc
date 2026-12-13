#include "conversions/mathToLibm.h"

#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_LOWERREMAININGMATHTOLIBMPASS
#include "dialect/Passes.h.inc"

namespace {

/// Why `op` cannot become libm calls, if it cannot for a reason other than
/// libm having no function for it.
std::optional<std::string> findUnsupported(Operation *op) {
  std::string reason;
  llvm::raw_string_ostream os(reason);
  // A kernel cannot call into the host's libm.
  if (op->getParentOfType<gpu::GPUModuleOp>()) {
    os << "cannot lower '" << op->getName()
       << "' in a gpu.module: device code has no libm";
    return reason;
  }
  SmallVector<Type> types(op->getOperandTypes());
  llvm::append_range(types, op->getResultTypes());
  for (Type type : types) {
    // Upstream unrolls a vector op into one call per element, which for a
    // scalable vector covers only the minimum number of elements.
    if (auto vector = dyn_cast<VectorType>(type)) {
      if (vector.isScalable()) {
        os << "cannot lower '" << op->getName()
           << "' on a scalable vector to libm calls";
        return reason;
      }
      type = vector.getElementType();
    }
    if (isa<ShapedType>(type)) {
      os << "cannot lower '" << op->getName() << "' on '" << type
         << "' to libm calls: bufferize it first";
      return reason;
    }
    if (!isa<FloatType>(type)) {
      os << "cannot lower '" << op->getName() << "' on '" << type
         << "' to libm calls: libm only has float functions "
            "(convert-math-to-funcs lowers integer math)";
      return reason;
    }
  }
  return std::nullopt;
}

/// After convert-to-llvm, a function named like a libm function (one the
/// input declares, or an earlier run of this pass) is an llvm.func, and
/// upstream's patterns call it with func.call regardless. Calls it with
/// llvm.call instead, checking that its type is the one the math op has.
LogicalResult fixCallsToLLVMFunctions(ModuleOp module) {
  SymbolTableCollection symbolTables;
  WalkResult result = module.walk([&](func::CallOp call) {
    auto callee = symbolTables.lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(
        call, call.getCalleeAttr());
    if (!callee)
      return WalkResult::advance();
    LLVM::LLVMFunctionType type = callee.getFunctionType();
    if (type.isVarArg() ||
        !llvm::equal(type.getParams(), call.getOperandTypes()) ||
        call.getNumResults() != 1 ||
        call.getResult(0).getType() != type.getReturnType()) {
      emitError(call.getLoc())
          << "cannot call libm's '" << call.getCallee()
          << "' for a math op: the module defines it with type " << type;
      return WalkResult::interrupt();
    }
    OpBuilder builder(call);
    auto llvmCall = LLVM::CallOp::create(builder, call.getLoc(), callee,
                                         call.getOperands());
    call.replaceAllUsesWith(llvmCall.getResults());
    call.erase();
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

struct LowerRemainingMathToLibmPass
    : public impl::LowerRemainingMathToLibmPassBase<
          LowerRemainingMathToLibmPass> {
  void runOnOperation() override {
    WalkResult unsupported = getOperation()->walk([](Operation *op) {
      if (!isa_and_nonnull<math::MathDialect>(op->getDialect()))
        return WalkResult::advance();
      if (std::optional<std::string> reason = findUnsupported(op)) {
        emitError(op->getLoc()) << *reason;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (unsupported.wasInterrupted())
      return signalPassFailure();

    // Upstream's patterns, applied as a conversion of the math ops only.
    // Every other op is legal, so the driver neither rewrites nor folds it.
    RewritePatternSet patterns(&getContext());
    populateMathToLibmConversionPatterns(patterns);
    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    target.addIllegalDialect<math::MathDialect>();
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))) ||
        failed(fixCallsToLLVMFunctions(getOperation())))
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
