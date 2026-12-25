#include "conversions/lowerMPIDialect.h"

#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/MPIToLLVM/MPIToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MPI/IR/MPI.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace dhir {

#define GEN_PASS_DEF_LOWERMPIDIALECTTOLLVMPASS
#include "dialect/Passes.h.inc"

namespace {

struct LowerMPIDialectToLLVMPass
    : public impl::LowerMPIDialectToLLVMPassBase<LowerMPIDialectToLLVMPass> {
  using LowerMPIDialectToLLVMPassBase::LowerMPIDialectToLLVMPassBase;
  void runOnOperation() override {
    ModuleOp module = getOperation();

    if (strided)
      module.walk([](Operation *op) {
        if (isa<mpi::SendOp, mpi::RecvOp>(op))
          op->setAttr("dhir.strided", UnitAttr::get(op->getContext()));
      });
    // Step 1: Set up conversion target
    MLIRContext *context = &getContext();

    LLVMConversionTarget target(*context);
    target.addLegalDialect<LLVM::LLVMDialect>();
    target.addLegalDialect<gpu::GPUDialect>();
    target.addIllegalDialect<mpi::MPIDialect>();

    // Step 2: Type converter
    LLVMTypeConverter typeConverter(context);

    // Step 3: Populate patterns
    RewritePatternSet patterns(context);
    mpi::populateMPIToLLVMConversionPatterns(typeConverter, patterns);
    populateFinalizeMemRefToLLVMConversionPatterns(typeConverter, patterns);

    // Step 4: Apply conversion
    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace dhir
} // namespace mlir
