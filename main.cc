#include "mlir/IR/Builders.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/SourceMgr.h"
#include "mlir/Parser/Parser.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Transforms/Passes.h"

#include <iostream>

#include "includes/dhirDialect.h"
#include "includes/dhirOps.h"
#include "includes/dhirTypes.h"
#include "includes/utils.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

#include "conversions/dhirtompi.h"
#include "conversions/lowerReplicateOp.h"
#include "conversions/lowerConvergeOp.h"
#include "conversions/affinetodhir.h"
#include "conversions/stdtodhir.h"
#include "conversions/linalgtodhir.h"

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/SCFToOpenMP/SCFToOpenMP.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/OpenMPToLLVM/ConvertOpenMPToLLVM.h"
#include "mlir/Conversion/MPIToLLVM/MPIToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"

#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/SCFToGPU/SCFToGPUPass.h"

#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/GPU/GPUToLLVMIRTranslation.h"
#include "mlir/Target/LLVM/NVVM/Target.h"

using namespace std;
using namespace mlir;

// Command-line options
static llvm::cl::opt<std::string>
    inpFileName(llvm::cl::Positional, llvm::cl::desc("<MLIR Input File>"),
                llvm::cl::Required);

static llvm::cl::opt<std::string>
    configFileName(llvm::cl::Positional,
                   llvm::cl::desc("<Cluster Config File>"), llvm::cl::Required);

static llvm::cl::opt<bool>
    dhirToMPI("dhir-to-mpi", llvm::cl::desc("Enable DHIR to MPI conversion"),
              llvm::cl::init(false));

static llvm::cl::opt<bool>
    lowerReplicate("lower-replicate",
                   llvm::cl::desc("Enable replicate operation lowering"),
                   llvm::cl::init(false));

static llvm::cl::opt<bool>
    lowerConverge("lower-converge",
                  llvm::cl::desc("Enable converge operation lowering"),
                  llvm::cl::init(false));

static llvm::cl::opt<bool>
    affineTodhir("affine-to-dhir",
                 llvm::cl::desc("Enable Affine to DHIR conversion"),
                 llvm::cl::init(false));

static llvm::cl::opt<bool>
    stdTodhir("std-to-dhir",
              llvm::cl::desc("Enable Std Dialects to DHIR conversion"),
              llvm::cl::init(false));

static llvm::cl::opt<bool>
    linalgTodhir("linalg-to-dhir",
                 llvm::cl::desc("Enable Linalg to DHIR conversion"),
                 llvm::cl::init(false));

static llvm::cl::opt<bool>
    lowerTollvm("lower-to-llvm", llvm::cl::desc("Lower everything to LLVM IR"),
                llvm::cl::init(false));

static llvm::cl::opt<bool> skipMpiInit(
    "skip-mpi-init",
    llvm::cl::desc("Skip emitting MPI_Init inside lowered schedule functions"),
    llvm::cl::init(false));

static llvm::cl::opt<bool> debugDepGraph(
    "debug-depgraph",
    llvm::cl::desc("Print dependency-graph, scheduling and dhir-to-mpi debug logs (incl. DOT graph) to stderr"),
    llvm::cl::init(false));

static llvm::cl::opt<std::string> mpiImpl(
    "mpi-impl",
    llvm::cl::desc("MPI implementation for lowering: openmpi or mpich (default: module DLTI value, else MPICH)"),
    llvm::cl::init(""));

// Set or remove "MPI:Implementation" in module's dlti.dl_spec while preserving other entries.
static void updateMpiImplDLTI(ModuleOp module, MLIRContext *ctx,
                              std::optional<StringRef> implValue)
{
    OpBuilder builder(ctx);
    StringAttr keyAttr = builder.getStringAttr("MPI:Implementation");
    SmallVector<DataLayoutEntryInterface> entries;
    if (auto oldSpec = module->getAttrOfType<DataLayoutSpecAttr>(
            DLTIDialect::kDataLayoutAttrName))
    {
        for (DataLayoutEntryInterface entry : oldSpec.getEntries())
            if (entry.getKey() != DataLayoutEntryKey(keyAttr))
                entries.push_back(entry);
    }
    if (implValue)
        entries.push_back(DataLayoutEntryAttr::get(keyAttr, builder.getStringAttr(*implValue)));

    if (entries.empty())
        module->removeAttr(DLTIDialect::kDataLayoutAttrName);
    else
        module->setAttr(DLTIDialect::kDataLayoutAttrName,
                        DataLayoutSpecAttr::get(ctx, entries));
}

int main(int argc, char *argv[])
{
  // Parse command-line options
  llvm::cl::ParseCommandLineOptions(argc, argv, "DHIR OPT Tool\n");
    mlir::dhir::depGraphDebugEnabled() = debugDepGraph;

    std::optional<StringRef> requestedMpiImpl;
    if (!mpiImpl.empty())
    {
        if (mpiImpl == "openmpi")
            requestedMpiImpl = "OpenMPI";
        else if (mpiImpl == "mpich")
            requestedMpiImpl = "MPICH";
        else
        {
            llvm::errs() << "Invalid --mpi-impl value '" << mpiImpl
                         << "' (expected 'openmpi' or 'mpich')\n";
            return 1;
        }
    }

  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect>();
  registry.insert<mlir::memref::MemRefDialect>();
  registry.insert<mlir::scf::SCFDialect>();
  registry.insert<mlir::arith::ArithDialect>();
  registry.insert<mlir::DLTIDialect>();
  registry.insert<mlir::affine::AffineDialect>();
  registry.insert<mlir::math::MathDialect>();
  registry.insert<mlir::omp::OpenMPDialect>();
  registry.insert<mlir::mpi::MPIDialect>();
  registry.insert<mlir::linalg::LinalgDialect>();
    registry.insert<mlir::dhir::DhirDialect>();

  MLIRContext context;
  context.allowUnregisteredDialects();
  context.getOrLoadDialect<mlir::DLTIDialect>();
  context.printOpOnDiagnostic(true);

  registerConvertNVVMToLLVMInterface(registry);
  ub::registerConvertUBToLLVMInterface(registry);
  registerConvertFuncToLLVMInterface(registry);
  cf::registerConvertControlFlowToLLVMInterface(registry);
  arith::registerConvertArithToLLVMInterface(registry);
  registerConvertMemRefToLLVMInterface(registry);
  registerConvertOpenMPToLLVMInterface(registry);
  mlir::vector::registerConvertVectorToLLVMInterface(registry);
    mlir::registerConvertMathToLLVMInterface(registry);

  // Register target interfaces
  NVVM::registerNVVMTargetInterfaceExternalModels(registry);

  // Register translations - CRITICAL for GPU module conversion
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerNVVMDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerGPUDialectTranslation(registry);

  context.appendDialectRegistry(registry);

  // Open input file
  std::string errorMsg;
  auto mlirFile = mlir::openInputFile(inpFileName, &errorMsg);

  if (!mlirFile) {
    llvm::errs() << "Failed to open file: " << errorMsg << "\n";
    return 1;
  }

  SystemTopology sys_topo = parseSystemConfig(configFileName);

  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(mlirFile), llvm::SMLoc());
    // Without a handler MLIR prints only errors; this also surfaces warnings.
    SourceMgrDiagnosticHandler diagHandler(sourceMgr, &context);

  // Parse MLIR module
  OwningOpRef<ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(sourceMgr, &context);

  if (!module) {
    llvm::errs() << "Failed to parse the MLIR file.\n";
    return 2;
  }

  // Add DLTI specifications
    attachDLTISpec(*module, &context, sys_topo);
    if (requestedMpiImpl)
        updateMpiImplDLTI(*module, &context, requestedMpiImpl);

  // Set up pass manager
  PassManager pm(&context);
  // context.disableMultithreading();
  // pm.enableIRPrinting();

  if (affineTodhir) {
    pm.addPass(mlir::dhir::createConvertAffineToDhirPass());
    pm.addPass(mlir::createLowerAffinePass());
  }

  if (linalgTodhir) {
    pm.addPass(mlir::dhir::createConvertLinalgToDhirPass());
    pm.addPass(mlir::createConvertLinalgToLoopsPass());
  }

  if (stdTodhir)
    pm.addPass(mlir::dhir::createConvertStdToDhirPass());

  if (lowerReplicate) {
    pm.addPass(mlir::dhir::createLowerReplicateOpPass());
  }

  if (lowerConverge) {
    pm.addPass(mlir::dhir::createLowerConvergeOpPass());
  }

  if (dhirToMPI) {
    pm.addPass(createSelectiveGPUConversionPass());
        mlir::dhir::ConvertDhirToMPIPassOptions mpiOpts;
        mpiOpts.emitMpiInit = !skipMpiInit;
        pm.addPass(mlir::dhir::createConvertDhirToMPIPass(mpiOpts));

    // GPU Related lowering

    // pm.nest<func::FuncOp>().addPass(createGpuMapParallelLoopsPass());
    pm.addPass(mlir::createConvertParallelLoopToGpuPass());
    pm.addPass(createGpuKernelOutliningPass());

    // Attach NVVM target with correct libdevice path
    GpuNVVMAttachTargetOptions gputargetOptions;
    gputargetOptions.chip = "sm_61";
    gputargetOptions.triple = "nvptx64-nvidia-cuda";
    pm.addPass(createGpuNVVMAttachTarget(gputargetOptions));
    pm.nest<mlir::gpu::GPUModuleOp>().addPass(mlir::createLowerAffinePass());
    pm.nest<mlir::gpu::GPUModuleOp>().addPass(createSCFToControlFlowPass());
    pm.nest<mlir::gpu::GPUModuleOp>().addPass(
        mlir::memref::createExpandStridedMetadataPass());
    pm.nest<mlir::gpu::GPUModuleOp>().addPass(createConvertGpuOpsToNVVMOps());
    pm.nest<mlir::gpu::GPUModuleOp>().addPass(
        createArithToLLVMConversionPass());
    pm.nest<mlir::gpu::GPUModuleOp>().addPass(createConvertIndexToLLVMPass());
    pm.nest<mlir::gpu::GPUModuleOp>().addPass(createUBToLLVMConversionPass());

    // Multi-Core Related Passes
    pm.addPass(mlir::createConvertSCFToOpenMPPass());
  }

  if (lowerTollvm) {

    pm.addNestedPass<func::FuncOp>(createGpuAsyncRegionPass());
    pm.addPass(mlir::createGpuDecomposeMemrefsPass());
    pm.addPass(createGpuToLLVMConversionPass());

    pm.addPass(createConvertNVVMToLLVMPass());

    pm.addPass(mlir::memref::createExpandStridedMetadataPass());
    pm.addPass(createSCFToControlFlowPass());
    pm.addPass(createConvertMPItoLLVM());
    pm.addPass(createArithToLLVMConversionPass());
    pm.addPass(mlir::createConvertIndexToLLVMPass());

    pm.addPass(mlir::createLowerAffinePass());

    // pm.addPass(createUBToLLVMConversionPass());

    pm.addPass(createConvertToLLVMPass());
    pm.addPass(createGpuModuleToBinaryPass());

    pm.addPass(mlir::createConvertOpenMPToLLVMPass());
    pm.addPass(createFinalizeMemRefToLLVMConversionPass());

    pm.addPass(createConvertFuncToLLVMPass());
    pm.addPass(createConvertControlFlowToLLVMPass());
    pm.addPass(mlir::createReconcileUnrealizedCastsPass());

    // pm.addPass(createCanonicalizerPass());
  }

  // Run passes
  if (failed(pm.run(module->getOperation()))) {
    llvm::errs() << "Failed to run passes\n";
    return 1;
  }

    // mlir-translate rejects non-LLVM dl_spec keys; drop the MPI:Implementation key dhir-opt relies on once
    // lowered (other user keys are left alone).
    if (lowerTollvm)
        updateMpiImplDLTI(*module, &context, std::nullopt);

  // Verify the module
  if (failed(mlir::verify(module->getOperation()))) {
    llvm::errs() << "Module verification failed\n";
    return 1;
  }

  // Print the transformed module
  module->print(llvm::outs());

  return 0;
}