// dhir-opt: the DHIR compiler driver, built on MlirOptMain.
//
// Every upstream MLIR dialect and pass is registered next to DHIR's, so
// pipelines can mix them freely:
//
//   dhir-opt in.mlir --pass-pipeline='builtin.module(dhir-bufferize,
//       dhir-attach-topology{config=cluster.json mpi-impl=openmpi},
//       dhir-pipeline{linalg-to-dhir std-to-dhir dhir-to-mpi lower-to-llvm})'
//
// The original interface still works and builds the same pipeline, minus
// dhir-bufferize (its input must already be bufferized):
//
//   dhir-opt <input> <config.json> [--affine-to-dhir] [--linalg-to-dhir]
//            [--std-to-dhir] [--lower-replicate] [--lower-converge]
//            [--dhir-to-mpi] [--lower-to-llvm] [--emit-mpi-init]
//            [--task-parallel-loops[=false]] [--task-parallel-min-work=N]
//            [--distribute-min-work=N]
//            [--mpi-impl=openmpi|mpich] [--gpu-binary-format=isa|bin|fatbin]
//
// Its stage flags select stages of dhir-pipeline, which always run in the order
// above, whatever the order of the flags.

// Not mlir/Conversion/Passes.h: compiling it takes 2 GB.
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/ConvertToLLVM/ToLLVMPass.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/GPUCommon/GPUCommonPass.h"
#include "mlir/Conversion/GPUToNVVM/GPUToNVVMPass.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/NVVMToLLVM/NVVMToLLVM.h"
#include "mlir/Conversion/OpenMPToLLVM/ConvertOpenMPToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/SCFToGPU/SCFToGPUPass.h"
#include "mlir/Conversion/SCFToOpenMP/SCFToOpenMP.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/ToolOutputFile.h"

#include "includes/registration.h"

#include "analysis/depGraph.h"
#include "conversions/affineToDhir.h"
#include "conversions/checkDeviceAccess.h"
#include "conversions/deallocateBuffers.h"
#include "conversions/dhirToMPI.h"
#include "conversions/foldConstantTransposes.h"
#include "conversions/fuseElementwise.h"
#include "conversions/gpuTarget.h"
#include "conversions/linalgToDhir.h"
#include "conversions/localWorkshare.h"
#include "conversions/lowerConvergeOp.h"
#include "conversions/lowerMPIDialect.h"
#include "conversions/lowerReplicateOp.h"
#include "conversions/mapGpuTasks.h"
#include "conversions/mathToLibm.h"
#include "conversions/ompCostModelPass.h"
#include "conversions/parallelizeTasks.h"
#include "conversions/stdToDhir.h"
#include "conversions/topology.h"
#include "conversions/upliftWhileToFor.h"
#include "conversions/wrapAsserts.h"

using namespace mlir;

namespace mlir::dhir {
#define GEN_PASS_REGISTRATION
#include "dialect/Passes.h.inc"
} // namespace mlir::dhir

//===----------------------------------------------------------------------===//
// dhir-pipeline: DHIR's fixed compilation pipeline
//===----------------------------------------------------------------------===//

namespace {

/// How gpu-module-to-binary embeds GPU kernels.
enum class GpuBinaryFormat { Isa, Bin, Fatbin };

StringRef getGpuBinaryFormatName(GpuBinaryFormat format) {
  switch (format) {
  case GpuBinaryFormat::Isa:
    return "isa";
  case GpuBinaryFormat::Bin:
    return "bin";
  case GpuBinaryFormat::Fatbin:
    return "fatbin";
  }
  llvm_unreachable("unknown GPU binary format");
}

#define DHIR_GPU_BINARY_FORMAT_DESC                                            \
  llvm::cl::desc("How GPU kernels are embedded: isa (PTX, which the CUDA "     \
                 "driver compiles when the program loads it; building needs "  \
                 "no CUDA toolkit), bin (a cubin, assembled by ptxas) or "     \
                 "fatbin (a fat binary, assembled by ptxas)")
#define DHIR_GPU_BINARY_FORMAT_VALUES                                          \
  llvm::cl::values(                                                            \
      clEnumValN(GpuBinaryFormat::Isa, "isa", "PTX"),                          \
      clEnumValN(GpuBinaryFormat::Bin, "bin", "cubin (ptxas)"),                \
      clEnumValN(GpuBinaryFormat::Fatbin, "fatbin", "fat binary (ptxas)"))

/// The description of task-parallel-min-work, with its default.
StringRef getTaskParallelMinWorkDesc() {
  static const std::string desc =
      "With task-parallel-loops, the least work of a loop nest in a task that "
      "runs on several OpenMP threads: its iterations times the ops in its "
      "body, a math function counting as 16 (0: every nest; default: " +
      std::to_string(dhir::ParallelizeTasksPassOptions().minWork) + ")";
  return desc;
}

/// The description of distribute-min-work, with its default.
StringRef getDistributeMinWorkDesc() {
  static const std::string desc =
      "During kernel selection, the work a CPU node does in the time of one "
      "message. All-GPU clusters use 32 times this estimate. Set to 0 to "
      "split every op that can be split (default " +
      std::to_string(dhir::ConvertLinalgToDhirPassOptions().minWork) + ")";
  return desc;
}

struct DhirLowerToLLVMOptions
    : public PassPipelineOptions<DhirLowerToLLVMOptions> {
  Option<GpuBinaryFormat> gpuBinaryFormat{
      *this, "gpu-binary-format", DHIR_GPU_BINARY_FORMAT_DESC,
      llvm::cl::init(GpuBinaryFormat::Isa), DHIR_GPU_BINARY_FORMAT_VALUES};
};

llvm::cl::OptionCategory
    legacyCategory("Original interface: dhir-opt <input> <config.json> "
                   "[stage flags]",
                   "Stage flags select stages of dhir-pipeline after "
                   "attaching the cluster config's topology.");

/// A modifier for a pass option that, if `enabled`, makes it an option of
/// dhir-opt's command line too.
struct OnCommandLine {
  bool enabled;

  template <typename OptionT> void apply(OptionT &option) const {
    if (!enabled)
      return;
    option.addSubCommand(llvm::cl::SubCommand::getTopLevel());
    option.addCategory(legacyCategory);
  }
};

/// The options of dhir-pipeline and, in legacyOptions, those of the original
/// interface.
struct DhirPipelineOptions : public PassPipelineOptions<DhirPipelineOptions> {
  explicit DhirPipelineOptions(bool onCommandLine = false)
      : cli{onCommandLine} {}

  // Before the options, whose initializers use it.
  OnCommandLine cli;

  Option<bool> affineToDhir{*this, "affine-to-dhir", cli,
                            llvm::cl::desc("Convert affine loops to DHIR")};
  Option<bool> printBands{*this, "print-affine-band-decisions", cli,
                          llvm::cl::desc("Explain affine band permutations")};
  Option<bool> upliftWhile{
      *this, "uplift-while-to-for", cli,
      llvm::cl::desc(
          "Raise counted CPU timestep loops before affine selection"),
      llvm::cl::init(true)};
  Option<bool> printUplift{
      *this, "print-uplift", cli,
      llvm::cl::desc("Explain counted-loop uplift decisions")};
  Option<bool> localHistogram{*this, "local-histogram", cli,
                              llvm::cl::desc("Privatize CPU integer scatters"),
                              llvm::cl::init(true)};
  Option<bool> profitability{
      *this, "profitability-fallback", cli,
      llvm::cl::desc("Decline unprofitable CPU partitioning")};
  Option<bool> printDistribution{
      *this, "print-distribution-decisions", cli,
      llvm::cl::desc("Explain kernel placement and communication estimates")};
  Option<bool> commReport{
      *this, "dhir-comm-report", cli,
      llvm::cl::desc("Report communication sites before LLVM lowering")};
  Option<bool> printOwnership{
      *this, "print-ownership", cli,
      llvm::cl::desc("Explain CPU ownership and halo transfers")};
  Option<bool> localWorkshare{
      *this, "local-workshare", cli,
      llvm::cl::desc("Share independent local rows after CPU task placement"),
      llvm::cl::init(true)};
  Option<bool> printWorkshare{
      *this, "print-local-workshare-decisions", cli,
      llvm::cl::desc("Explain local worksharing decisions")};
  Option<bool> ompCostReport{
      *this, "dhir-omp-cost-model-report", cli,
      llvm::cl::desc("Report CPU workload after affine selection")};
  Option<int> ompThreads{
      *this, "dhir-omp-threads", cli,
      llvm::cl::desc("Override the report's OpenMP team size")};
  Option<int64_t> ompL1Bytes{
      *this, "dhir-omp-l1-bytes", cli,
      llvm::cl::desc("Override L1 data capacity in bytes")};
  Option<int64_t> ompLLCBytes{
      *this, "dhir-omp-llc-bytes", cli,
      llvm::cl::desc("Override last-level cache capacity in bytes")};
  Option<bool> linalgToDhir{*this, "linalg-to-dhir", cli,
                            llvm::cl::desc("Convert linalg ops to DHIR tasks")};
  Option<bool> stdToDhir{*this, "std-to-dhir", cli,
                         llvm::cl::desc("Convert functions to dhir.schedule")};
  Option<bool> lowerReplicate{*this, "lower-replicate", cli,
                              llvm::cl::desc("Lower dhir.replicate to tasks")};
  Option<bool> lowerConverge{*this, "lower-converge", cli,
                             llvm::cl::desc("Lower dhir.converge")};
  Option<bool> dhirToMpi{
      *this, "dhir-to-mpi", cli,
      llvm::cl::desc("Lower DHIR to MPI, OpenMP and GPU dialects")};
  Option<bool> lowerToLlvm{
      *this, "lower-to-llvm", cli,
      llvm::cl::desc("Lower everything to the LLVM dialect")};
  Option<bool> emitMpiInit{
      *this, "emit-mpi-init", cli,
      llvm::cl::desc("Emit MPI_Init inside lowered schedule functions (by "
                     "default the caller initializes MPI)"),
      llvm::cl::init(false)};
  Option<int64_t> distributeMinWork{
      *this, "distribute-min-work", cli,
      llvm::cl::desc(getDistributeMinWorkDesc()),
      llvm::cl::init(dhir::ConvertLinalgToDhirPassOptions().minWork)};
  Option<bool> taskParallelLoops{
      *this, "task-parallel-loops", cli,
      llvm::cl::desc("With linalg-to-dhir or lower-replicate, run the loops "
                     "inside tasks on several OpenMP threads (default; "
                     "=false: sequential loops)"),
      llvm::cl::init(true)};
  Option<int64_t> taskParallelMinWork{
      *this, "task-parallel-min-work", cli,
      llvm::cl::desc(getTaskParallelMinWorkDesc()),
      llvm::cl::init(dhir::ParallelizeTasksPassOptions().minWork)};
  Option<GpuBinaryFormat> gpuBinaryFormat{*this,
                                          "gpu-binary-format",
                                          cli,
                                          DHIR_GPU_BINARY_FORMAT_DESC,
                                          llvm::cl::init(GpuBinaryFormat::Isa),
                                          DHIR_GPU_BINARY_FORMAT_VALUES};
};

/// Passes that lower the remaining MPI, OpenMP, GPU and standard dialects to
/// the LLVM dialect.
void buildDhirLowerToLLVMPipeline(OpPassManager &pm,
                                  GpuBinaryFormat gpuBinaryFormat) {
  // convert-dhir-to-mpi emits the same constants, comparisons and views again
  // for every level and task: without them, there is less to lower and to
  // compile.
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());

  // gpu-to-llvm lowers cf.assert, which needs a region that may have several
  // blocks.
  pm.addPass(dhir::createWrapAssertsPass());
  pm.addNestedPass<func::FuncOp>(createGpuAsyncRegionPass());
  pm.addPass(createGpuDecomposeMemrefsPass());
  pm.addPass(createGpuToLLVMConversionPass());
  pm.addPass(createConvertNVVMToLLVMPass());

  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createSCFToControlFlowPass());
  pm.addPass(dhir::createLowerMPIDialectToLLVMPass());
  pm.addPass(createArithToLLVMConversionPass());
  pm.addPass(createConvertIndexToLLVMPass());
  pm.addPass(createLowerAffinePass());

  pm.addPass(createConvertToLLVMPass());
  pm.addPass(dhir::createLowerRemainingMathToLibmPass());
  // dhir-lower-math-to-libm leaves func.call and func.func behind and, for
  // vector ops, the vector.extract and vector.insert of the unrolling.
  pm.addPass(createConvertToLLVMPass());
  pm.addPass(dhir::createCheckLibdevicePass());
  GpuModuleToBinaryPassOptions binaryOptions;
  binaryOptions.compilationTarget = getGpuBinaryFormatName(gpuBinaryFormat);
  pm.addPass(createGpuModuleToBinaryPass(binaryOptions));
  pm.addPass(createConvertOpenMPToLLVMPass());
  pm.addPass(createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(createConvertFuncToLLVMPass());
  pm.addPass(createConvertControlFlowToLLVMPass());
  pm.addPass(createReconcileUnrealizedCastsPass());

  // Only the MPI lowering reads MPI:Implementation, and mlir-translate rejects
  // DLTI keys it does not know, so drop it now.
  pm.addPass(dhir::createStripMPIImplementationPass());
}

struct DhirBufferizeOptions : public PassPipelineOptions<DhirBufferizeOptions> {
  Option<bool> fuseElementwise{
      *this, "fuse-elementwise",
      llvm::cl::desc("Fuse elementwise linalg ops into the op that reads their "
                     "result (dhir-fuse-elementwise; default)"),
      llvm::cl::init(true)};
};

/// Bufferizes a tensor-level module for DHIR: weights that are transposed are
/// transposed here, not at run time, elementwise ops are fused so that they do
/// not each become a task, function results become
/// trailing out-params (the calling convention of the generated C drivers),
/// and every buffer the module allocates is freed after its last use.
void buildDhirBufferizePipeline(OpPassManager &pm,
                                const DhirBufferizeOptions &options) {
  pm.addPass(dhir::createFoldConstantTransposesPass());
  if (options.fuseElementwise)
    pm.addPass(dhir::createFuseElementwisePass());
  bufferization::OneShotBufferizePassOptions bufferizeOptions;
  bufferizeOptions.bufferizeFunctionBoundaries = true;
  pm.addPass(bufferization::createOneShotBufferizePass(bufferizeOptions));
  bufferization::BufferResultsToOutParamsPassOptions outParamsOptions;
  outParamsOptions.modifyPublicFunctions = true;
  pm.addPass(
      bufferization::createBufferResultsToOutParamsPass(outParamsOptions));
  pm.addPass(dhir::createDeallocateBuffersPass());
}

/// Warns about options that were given, to dhir-pipeline or in the original
/// interface, but that only a stage that is not selected reads: they would
/// otherwise be ignored silently.
void warnAboutIgnoredOptions(const DhirPipelineOptions &options) {
  auto warnUnless = [](bool stage, const llvm::cl::Option &option,
                       bool hasValue, StringRef stageName) {
    if (hasValue && !stage)
      llvm::errs() << "warning: " << option.ArgStr << " has no effect without "
                   << stageName << "\n";
  };
  bool selectsLoops = options.affineToDhir || options.ompCostReport;
  warnUnless(selectsLoops, options.printBands, options.printBands.hasValue(),
             "affine-to-dhir or dhir-omp-cost-model-report");
  warnUnless(selectsLoops, options.upliftWhile, options.upliftWhile.hasValue(),
             "affine-to-dhir or dhir-omp-cost-model-report");
  warnUnless(selectsLoops && options.upliftWhile, options.printUplift,
             options.printUplift.hasValue(), "counted-loop uplift");
  warnUnless(options.dhirToMpi, options.commReport,
             options.commReport.hasValue(), "dhir-to-mpi");
  warnUnless(options.dhirToMpi, options.printOwnership,
             options.printOwnership.hasValue(), "dhir-to-mpi");
  warnUnless(selectsLoops || options.linalgToDhir, options.printDistribution,
             options.printDistribution.hasValue(), "kernel selection");
  warnUnless(options.lowerReplicate, options.localHistogram,
             options.localHistogram.hasValue(), "lower-replicate");
  warnUnless(selectsLoops || options.linalgToDhir, options.profitability,
             options.profitability.hasValue(), "kernel selection");
  bool canWorkshare = options.dhirToMpi || (options.lowerReplicate &&
                                            options.localWorkshare.hasValue());
  warnUnless(canWorkshare, options.localWorkshare,
             options.localWorkshare.hasValue(),
             "dhir-to-mpi or lower-replicate");
  warnUnless(canWorkshare && options.localWorkshare &&
                 options.taskParallelLoops,
             options.printWorkshare, options.printWorkshare.hasValue(),
             "local worksharing");
  warnUnless(options.ompCostReport, options.ompThreads,
             options.ompThreads.hasValue(), "dhir-omp-cost-model-report");
  warnUnless(options.ompCostReport, options.ompL1Bytes,
             options.ompL1Bytes.hasValue(), "dhir-omp-cost-model-report");
  warnUnless(options.ompCostReport, options.ompLLCBytes,
             options.ompLLCBytes.hasValue(), "dhir-omp-cost-model-report");
  bool makesLoops = options.linalgToDhir || options.lowerReplicate;
  warnUnless(makesLoops, options.taskParallelLoops,
             options.taskParallelLoops.hasValue(),
             "linalg-to-dhir or lower-replicate");
  warnUnless(
      makesLoops && options.taskParallelLoops, options.taskParallelMinWork,
      options.taskParallelMinWork.hasValue(),
      makesLoops ? "task-parallel-loops" : "linalg-to-dhir or lower-replicate");
  warnUnless(selectsLoops || options.linalgToDhir, options.distributeMinWork,
             options.distributeMinWork.hasValue(),
             "linalg-to-dhir or affine-to-dhir");
  warnUnless(options.dhirToMpi, options.emitMpiInit,
             options.emitMpiInit.hasValue(), "dhir-to-mpi");
  warnUnless(options.lowerToLlvm, options.gpuBinaryFormat,
             options.gpuBinaryFormat.hasValue(), "lower-to-llvm");
}

void buildDhirPipeline(OpPassManager &pm, const DhirPipelineOptions &options) {
  warnAboutIgnoredOptions(options);

  dhir::ParallelizeTasksPassOptions parallelOptions;
  parallelOptions.minWork = options.taskParallelMinWork;
  parallelOptions.parallelLoops = options.taskParallelLoops;

  if (options.affineToDhir || options.ompCostReport) {
    if (options.upliftWhile) {
      dhir::UpliftWhileToForPassOptions uplift;
      uplift.printDecisions = options.printUplift;
      pm.addPass(dhir::createUpliftWhileToForPass(uplift));
    }
    dhir::ConvertAffineToDhirPassOptions affineOptions;
    affineOptions.printBands = options.printBands;
    // Keep both loop bands and indexing maps until the joint assignment is
    // fixed. Loop-only invocations retain their opt-in profitability policy.
    affineOptions.includeMapped = options.linalgToDhir;
    affineOptions.minWork =
        (options.linalgToDhir || options.distributeMinWork.hasValue())
            ? static_cast<int64_t>(options.distributeMinWork)
            : 0;
    affineOptions.profitability = options.profitability;
    affineOptions.printDistribution = options.printDistribution;
    pm.addPass(dhir::createConvertAffineToDhirPass(affineOptions));
  }
  if (options.ompCostReport) {
    dhir::OMPCostModelReportPassOptions report;
    report.threads = options.ompThreads;
    report.l1Bytes = options.ompL1Bytes;
    report.llcBytes = options.ompLLCBytes;
    pm.addPass(dhir::createOMPCostModelReportPass(report));
  }
  if (options.affineToDhir)
    pm.addPass(createLowerAffinePass());

  if (options.linalgToDhir) {
    if (!options.affineToDhir && !options.ompCostReport) {
      dhir::ConvertLinalgToDhirPassOptions linalgOptions;
      linalgOptions.minWork = options.distributeMinWork;
      linalgOptions.printDistribution = options.printDistribution;
      linalgOptions.profitability = options.profitability;
      pm.addPass(dhir::createConvertLinalgToDhirPass(linalgOptions));
    }
    // Joint discovery can already have formed a projected parallel band.
    // Apply the serial opt-out even when lower-replicate is omitted.
    if (options.taskParallelLoops || options.affineToDhir)
      pm.addPass(dhir::createParallelizeTasksPass(parallelOptions));
    pm.addPass(createConvertLinalgToLoopsPass());
  }

  auto addWorkshare = [&] {
    if (!options.localWorkshare || !options.taskParallelLoops)
      return;
    dhir::LocalWorksharePassOptions workshare;
    workshare.printDecisions = options.printWorkshare;
    pm.addPass(dhir::createLocalWorksharePass(workshare));
  };

  if (options.stdToDhir)
    pm.addPass(dhir::createConvertStdToDhirPass());
  if (options.lowerReplicate) {
    dhir::LowerReplicateOpPassOptions replicate;
    replicate.minimumWork = options.taskParallelMinWork;
    replicate.localHistogram =
        options.localHistogram && options.taskParallelLoops;
    pm.addPass(dhir::createLowerReplicateOpPass(replicate));
    // Keep the default checkpoint resumable. An explicit request on
    // the replicate stage alone permits inspection before OpenMP lowering.
    pm.addPass(dhir::createParallelizeTasksPass(parallelOptions));
    if (!options.dhirToMpi && options.localWorkshare.hasValue())
      addWorkshare();
  }
  if (options.lowerConverge)
    pm.addPass(dhir::createLowerConvergeOpPass());

  if (options.dhirToMpi) {
    // Schedule verification needs the original, untiled access relations.
    // The MPI pass prepares isolated GPU payloads after verification.
    dhir::ConvertDhirToMPIPassOptions mpiOptions;
    mpiOptions.emitMpiInit = options.emitMpiInit;
    mpiOptions.printOwnership = options.printOwnership;
    mpiOptions.commReport = options.commReport;
    pm.addPass(dhir::createConvertDhirToMPIPass(mpiOptions));

    // GPU tasks.
    pm.addPass(createConvertParallelLoopToGpuPass());
    pm.addPass(createGpuKernelOutliningPass());
    pm.addPass(dhir::createCheckDeviceAccessPass());
    pm.addPass(dhir::createAttachGpuTargetPass());
    OpPassManager &gpuPm = pm.nest<gpu::GPUModuleOp>();
    gpuPm.addPass(createLowerAffinePass());
    gpuPm.addPass(createSCFToControlFlowPass());
    gpuPm.addPass(memref::createExpandStridedMetadataPass());
    gpuPm.addPass(createConvertGpuOpsToNVVMOps());
    gpuPm.addPass(createArithToLLVMConversionPass());
    gpuPm.addPass(createConvertIndexToLLVMPass());
    gpuPm.addPass(createUBToLLVMConversionPass());

    // Keep the task checkpoint free of worksharing rewrites until after
    // communication planning and GPU outlining.
    addWorkshare();
    pm.addPass(createConvertSCFToOpenMPPass());
  }

  if (options.lowerToLlvm)
    buildDhirLowerToLLVMPipeline(pm, options.gpuBinaryFormat);
}

void registerDhirPassesAndPipelines() {
  dhir::registerDhirPasses();
  PassPipelineRegistration<DhirPipelineOptions>(
      "dhir-pipeline",
      "DHIR's compilation pipeline; the selected stages always run in the "
      "order affine-to-dhir, linalg-to-dhir, std-to-dhir, lower-replicate, "
      "lower-converge, dhir-to-mpi, lower-to-llvm",
      buildDhirPipeline);
  PassPipelineRegistration<DhirBufferizeOptions>(
      "dhir-bufferize",
      "Bufferize tensor-level input for DHIR: results become out-params and "
      "every buffer the module allocates is freed after its last use",
      buildDhirBufferizePipeline);
  PassPipelineRegistration<DhirLowerToLLVMOptions>(
      "dhir-lower-to-llvm",
      "Lower MPI, OpenMP, GPU and standard dialects to the LLVM dialect",
      [](OpPassManager &pm, const DhirLowerToLLVMOptions &options) {
        buildDhirLowerToLLVMPipeline(pm, options.gpuBinaryFormat);
      });
}

//===----------------------------------------------------------------------===//
// Original interface: dhir-opt <input> <config.json> [stage flags]
//===----------------------------------------------------------------------===//

// MlirOptMain's own registerAndParseCLIOptions declares a single positional
// argument, so the tool declares its positionals itself: the input, then the
// original interface's cluster config.
llvm::cl::opt<std::string> inputFilename(llvm::cl::Positional,
                                         llvm::cl::desc("<input file>"),
                                         llvm::cl::init("-"));
llvm::cl::opt<std::string>
    legacyConfig(llvm::cl::Positional,
                 llvm::cl::desc("[<cluster config.json>]"));
llvm::cl::opt<std::string> outputFilename("o",
                                          llvm::cl::desc("Output filename"),
                                          llvm::cl::value_desc("filename"),
                                          llvm::cl::init("-"));

/// The stage flags and the options that go with them.
DhirPipelineOptions legacyOptions(/*onCommandLine=*/true);

llvm::cl::opt<bool> skipMpiInit(
    "skip-mpi-init",
    llvm::cl::desc("Do not emit MPI_Init inside lowered schedule functions "
                   "(the default; kept for existing command lines)"),
    llvm::cl::cat(legacyCategory));
llvm::cl::opt<std::string>
    mpiImpl("mpi-impl",
            llvm::cl::desc("MPI implementation for lowering: openmpi or mpich "
                           "(default: the module's \"MPI:Implementation\" "
                           "DLTI entry, which lowering MPI ops needs)"),
            llvm::cl::cat(legacyCategory));

llvm::cl::opt<bool> debugDepGraph(
    "debug-depgraph",
    llvm::cl::desc("Print dependency-graph, scheduling and dhir-to-mpi debug "
                   "logs (incl. DOT graph) to stderr"));

/// Whether the command line asks for the original interface: it gives a cluster
/// config or, whatever its value, one of the interface's options.
bool usesLegacyInterface() {
  return !legacyConfig.empty() ||
         llvm::any_of(llvm::cl::getRegisteredOptions(), [](const auto &entry) {
           const llvm::cl::Option *option = entry.second;
           return option->getNumOccurrences() > 0 &&
                  llvm::is_contained(option->Categories, &legacyCategory);
         });
}

/// The pipeline for the original interface: attach the topology, which fails
/// without a config, then the selected stages of dhir-pipeline.
void buildLegacyPipeline(OpPassManager &pm, StringRef config) {
  dhir::AttachTopologyPassOptions topologyOptions;
  topologyOptions.config = config.str();
  topologyOptions.mpiImpl = mpiImpl;
  pm.addPass(dhir::createAttachTopologyPass(topologyOptions));

  buildDhirPipeline(pm, legacyOptions);
}

/// Runs MlirOptMain on the given files, as mlir-opt does. A copy of upstream's
/// MlirOptMain(argc, argv, input, output, registry), which builds its own
/// MlirOptMainConfig from the command line and so cannot take the original
/// interface's pipeline.
LogicalResult runOptMain(StringRef inputFilename, StringRef outputFilename,
                         DialectRegistry &registry,
                         const MlirOptMainConfig &config) {
  if (config.shouldShowDialects()) {
    llvm::outs() << "Available Dialects: ";
    llvm::interleaveComma(registry.getRegisteredDialectNames(), llvm::outs());
    llvm::outs() << "\n";
    return success();
  }
  if (config.shouldListPasses()) {
    printRegisteredPasses();
    return success();
  }

  // As mlir-opt does, so that a missing input does not look like a hang.
  if (inputFilename == "-" &&
      llvm::sys::Process::FileDescriptorIsDisplayed(fileno(stdin)))
    llvm::errs() << "(processing input from stdin now, hit ctrl-c/ctrl-d to "
                    "interrupt)\n";

  std::string errorMessage;
  std::unique_ptr<llvm::MemoryBuffer> input =
      openInputFile(inputFilename, &errorMessage);
  if (!input) {
    llvm::errs() << errorMessage << "\n";
    return failure();
  }
  std::unique_ptr<llvm::ToolOutputFile> output =
      openOutputFile(outputFilename, &errorMessage);
  if (!output) {
    llvm::errs() << errorMessage << "\n";
    return failure();
  }
  if (failed(MlirOptMain(output->os(), std::move(input), registry, config)))
    return failure();
  output->keep();
  return success();
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM initLLVM(argc, argv);

  DialectRegistry registry;
  dhir::registerDialectsAndExtensions(registry);

  registerAllPasses();
  registerDhirPassesAndPipelines();

  // registerAndParseCLIOptions would also declare the input and -o, which this
  // tool declares itself (see inputFilename).
  std::string helpHeader = registerCLIOptions("DHIR compiler driver", registry);
  llvm::cl::ParseCommandLineOptions(argc, argv, helpHeader);
  dhir::depGraphDebugEnabled() = debugDepGraph;

  MlirOptMainConfig config = MlirOptMainConfig::createFromCLOptions();
  if (usesLegacyInterface()) {
    if (legacyOptions.emitMpiInit && skipMpiInit) {
      llvm::errs() << "error: --emit-mpi-init and --skip-mpi-init cannot be "
                      "combined\n";
      return EXIT_FAILURE;
    }
    if (!mpiImpl.empty() && failed(dhir::parseMpiImplementation(mpiImpl))) {
      llvm::errs() << "error: invalid --mpi-impl value '" << mpiImpl
                   << "' (expected 'openmpi' or 'mpich')\n";
      return EXIT_FAILURE;
    }
    // A missing config file usually means a pass option was written
    // `--name value`: its value then lands in this second positional. Say so.
    if (!legacyConfig.empty() &&
        !llvm::sys::fs::exists(legacyConfig.getValue())) {
      llvm::errs() << "error: no cluster config '" << legacyConfig
                   << "' (the second positional argument is read as one; give "
                      "pass options as --name=value)\n";
      return EXIT_FAILURE;
    }
    // The original interface owns the pipeline. Append the command line's
    // passes after its stages (so that --dump-pass-pipeline, which
    // setupPassPipeline handles, shows the stages) and fail if there were any,
    // rather than drop them silently.
    MlirOptMainConfig cliConfig = config;
    config.setPassPipelineSetupFn(
        [cliConfig, configPath = legacyConfig.getValue()](
            PassManager &pm) -> LogicalResult {
          buildLegacyPipeline(pm, configPath);
          size_t stages = pm.size();
          if (failed(cliConfig.setupPassPipeline(pm)))
            return failure();
          if (pm.size() != stages)
            return emitError(UnknownLoc::get(pm.getContext()))
                   << "a cluster config argument and stage flags cannot be "
                      "combined with --pass-pipeline or pass options; use "
                      "dhir-attach-topology and dhir-pipeline instead";
          return success();
        });
    // The original driver accepted ops from unregistered dialects.
    config.allowUnregisteredDialects(true);
  }

  return asMainReturnCode(
      runOptMain(inputFilename, outputFilename, registry, config));
}
