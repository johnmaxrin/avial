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

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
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
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/ToolOutputFile.h"

#include "includes/registration.h"

#include "analysis/bodyWrites.h"
#include "conversions/affinetodhir.h"
#include "conversions/checkDeviceAccess.h"
#include "conversions/dhirtompi.h"
#include "conversions/foldConstantTransposes.h"
#include "conversions/gpuTarget.h"
#include "conversions/linalgtodhir.h"
#include "conversions/lowerConvergeOp.h"
#include "conversions/lowerReplicateOp.h"
#include "conversions/mathToLibm.h"
#include "conversions/parallelizeTasks.h"
#include "conversions/stdtodhir.h"
#include "conversions/topology.h"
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

/// The description of --task-parallel-min-work and of dhir-pipeline's option.
StringRef getTaskParallelMinWorkDesc() {
  static const std::string desc =
      "With task-parallel-loops, the least work of a loop nest in a task that "
      "runs on several OpenMP threads: its iterations times the ops in its "
      "body, a math function counting as 16 (0: every nest; default: " +
      std::to_string(dhir::ParallelizeTasksPassOptions().minWork) + ")";
  return desc;
}

/// The description of --distribute-min-work and of dhir-pipeline's option.
StringRef getDistributeMinWorkDesc() {
  static const std::string desc =
      "With linalg-to-dhir, the work (as for task-parallel-min-work) that "
      "takes as long as one message between the nodes: an op is split over the "
      "nodes if that saves more than its messages cost (0: split every op that "
      "can be; default: " +
      std::to_string(dhir::ConvertLinalgToDhirPassOptions().minWork) + ")";
  return desc;
}

struct DhirLowerToLLVMOptions
    : public PassPipelineOptions<DhirLowerToLLVMOptions> {
  Option<GpuBinaryFormat> gpuBinaryFormat{
      *this, "gpu-binary-format", DHIR_GPU_BINARY_FORMAT_DESC,
      llvm::cl::init(GpuBinaryFormat::Isa), DHIR_GPU_BINARY_FORMAT_VALUES};
};

struct DhirPipelineOptions : public PassPipelineOptions<DhirPipelineOptions> {
  Option<bool> affineToDhir{*this, "affine-to-dhir",
                            llvm::cl::desc("Convert affine loops to DHIR")};
  Option<bool> linalgToDhir{*this, "linalg-to-dhir",
                            llvm::cl::desc("Convert linalg ops to DHIR tasks")};
  Option<bool> stdToDhir{*this, "std-to-dhir",
                         llvm::cl::desc("Convert functions to dhir.schedule")};
  Option<bool> lowerReplicate{*this, "lower-replicate",
                              llvm::cl::desc("Lower dhir.replicate to tasks")};
  Option<bool> lowerConverge{*this, "lower-converge",
                             llvm::cl::desc("Lower dhir.converge")};
  Option<bool> dhirToMpi{
      *this, "dhir-to-mpi",
      llvm::cl::desc("Lower DHIR to MPI, OpenMP and GPU dialects")};
  Option<bool> lowerToLlvm{
      *this, "lower-to-llvm",
      llvm::cl::desc("Lower everything to the LLVM dialect")};
  Option<bool> emitMpiInit{
      *this, "emit-mpi-init",
      llvm::cl::desc("Emit MPI_Init inside lowered schedule functions (by "
                     "default the caller initializes MPI)"),
      llvm::cl::init(false)};
  Option<int64_t> distributeMinWork{
      *this, "distribute-min-work", llvm::cl::desc(getDistributeMinWorkDesc()),
      llvm::cl::init(dhir::ConvertLinalgToDhirPassOptions().minWork)};
  Option<bool> taskParallelLoops{
      *this, "task-parallel-loops",
      llvm::cl::desc("With linalg-to-dhir or lower-replicate, run the loops "
                     "inside tasks on several OpenMP threads (false: "
                     "sequential loops)"),
      llvm::cl::init(true)};
  Option<int64_t> taskParallelMinWork{
      *this, "task-parallel-min-work",
      llvm::cl::desc(getTaskParallelMinWorkDesc()),
      llvm::cl::init(dhir::ParallelizeTasksPassOptions().minWork)};
  Option<GpuBinaryFormat> gpuBinaryFormat{
      *this, "gpu-binary-format", DHIR_GPU_BINARY_FORMAT_DESC,
      llvm::cl::init(GpuBinaryFormat::Isa), DHIR_GPU_BINARY_FORMAT_VALUES};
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

/// The arguments of `func` whose buffers `value` may be, or a view of: an
/// arith.select or scf.if picks one of several. `*nothingElse`, if given, says
/// whether it can only be one of them: false if it may be a buffer the function
/// allocates, a global, or a value that cannot be traced (a call or loop
/// result), which may be any buffer.
static SmallVector<BlockArgument>
getFunctionArgumentRoots(Value value, func::FuncOp func,
                         bool *nothingElse = nullptr) {
  SmallVector<Value> bases;
  bool traced = collectUnderlyingMemRefs(value, bases);
  SmallVector<BlockArgument> args;
  for (Value base : bases)
    if (auto arg = dyn_cast<BlockArgument>(base);
        arg && arg.getOwner() == &func.getBody().front())
      args.push_back(arg);
  if (nothingElse)
    *nothingElse = traced && args.size() == bases.size();
  return args;
}

/// dhir-bufferize's last step: frees every buffer the module allocates after
/// its last use, once it has checked that the module's buffers can all be given
/// an owner. It is buffer-deallocation-pipeline, run function by function: a
/// function that frees buffers itself (memref.dealloc, which the pipeline
/// rejects) is left to do so, and the module's other functions are still
/// processed. Such a function may not free an argument if a processed function
/// calls it: the caller would free the buffer again after the call.
struct DeallocateBuffersPass
    : public PassWrapper<DeallocateBuffersPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DeallocateBuffersPass)

  // The passes of bufferization::buildBufferDeallocationPipeline before and
  // after its ownership-based-buffer-deallocation, as of LLVM 23.1
  // (BufferizationPipelines.cpp): re-sync when bumping LLVM. runOnOperation
  // runs `prepare` and ownership-based deallocation on each function that has
  // no memref.dealloc, and `finish` on the module. `prepare` is kept off the
  // other functions: its expand-realloc, which emits no dealloc, would leak the
  // buffer a memref.realloc replaces in a function that frees its own buffers.
  DeallocateBuffersPass()
      : prepare(func::FuncOp::getOperationName()),
        finish(ModuleOp::getOperationName()) {
    memref::ExpandReallocPassOptions expandReallocOptions;
    expandReallocOptions.emitDeallocs = false;
    prepare.addPass(memref::createExpandReallocPass(expandReallocOptions));
    prepare.addPass(createCanonicalizerPass());
    finish.addPass(createCanonicalizerPass());
    finish.addPass(bufferization::createBufferDeallocationSimplificationPass());
    finish.addPass(bufferization::createLowerDeallocationsPass());
    finish.addPass(createCSEPass());
    finish.addPass(createCanonicalizerPass());
  }
  DeallocateBuffersPass(const DeallocateBuffersPass &other)
      : PassWrapper(other), prepare(other.prepare), finish(other.finish) {}

  StringRef getArgument() const override { return "dhir-deallocate-buffers"; }
  StringRef getDescription() const override {
    return "Free every buffer the module allocates (buffer-deallocation-"
           "pipeline, per function), rejecting buffers whose owner is unknown";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    prepare.getDependentDialects(registry);
    finish.getDependentDialects(registry);
    // Those of ownership-based-buffer-deallocation.
    registry.insert<bufferization::BufferizationDialect, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();

    // buffer-deallocation-pipeline assumes the caller owns a buffer a call
    // returns, but a declared function's may be a view of an argument or
    // memory it keeps: freeing it would be an invalid free.
    WalkResult external = module.walk([](func::CallOp call) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee || !callee.isDeclaration() ||
          llvm::none_of(call.getResultTypes(), llvm::IsaPred<BaseMemRefType>))
        return WalkResult::advance();
      call.emitOpError()
          << "takes a buffer from the declared function '" << callee.getName()
          << "', which dhir-bufferize cannot free without knowing whether the "
             "caller owns it; pass it through a memref argument instead";
      return WalkResult::interrupt();
    });
    if (external.wasInterrupted())
      return signalPassFailure();

    // ownership-based-buffer-deallocation rejects memref.dealloc, so a
    // function that already frees buffers is left to free its own. For every
    // function, the arguments it frees, each with what frees it: a
    // memref.dealloc (only in a function left alone), or a call that passes it
    // to a function that frees it. What may free any of several buffers counts
    // as freeing each argument among them; one that cannot be traced (a call or
    // loop result) counts only for the arguments it visibly may be, as taking
    // it for every argument would reject functions that free none.
    SmallVector<func::FuncOp> functions, processed;
    DenseMap<Operation *, llvm::MapVector<unsigned, Operation *>> freedArgs;
    module.walk([&](func::FuncOp func) {
      if (func.isExternal())
        return;
      memref::DeallocOp existing;
      llvm::MapVector<unsigned, Operation *> freed;
      func.walk([&](memref::DeallocOp dealloc) {
        if (!existing)
          existing = dealloc;
        for (BlockArgument arg :
             getFunctionArgumentRoots(dealloc.getMemref(), func))
          freed.insert({arg.getArgNumber(), dealloc});
      });
      functions.push_back(func);
      freedArgs[func] = std::move(freed);
      if (!existing) {
        processed.push_back(func);
        return;
      }
      existing.emitWarning()
          << "'" << func.getName()
          << "' frees its own buffers; dhir-bufferize leaves deallocation in "
             "it to the function";
    });

    // The arguments a call frees: those that its callee frees, which the call
    // passes as `operand`s.
    auto forEachFreedOperand =
        [&](func::CallOp call,
            function_ref<void(unsigned, Value, Operation *)> fn) {
          auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr());
          auto it = callee ? freedArgs.find(callee) : freedArgs.end();
          if (it == freedArgs.end())
            return;
          // A copy: `fn` may add to the callee's own list (recursion).
          SmallVector<std::pair<unsigned, Operation *>> freed(
              it->second.begin(), it->second.end());
          for (auto [index, freer] : freed)
            if (index < call.getNumOperands())
              fn(index, call.getOperand(index), freer);
        };

    // A function that passes an argument to one that frees it frees it too,
    // through any number of calls. That holds for a processed function as
    // well: ownership-based deallocation leaves its arguments to the callee.
    for (bool changed = true; changed;) {
      changed = false;
      for (func::FuncOp func : functions) {
        func.walk([&](func::CallOp call) {
          forEachFreedOperand(call, [&](unsigned, Value operand, Operation *) {
            for (BlockArgument arg : getFunctionArgumentRoots(operand, func))
              changed |=
                  freedArgs[func].insert({arg.getArgNumber(), call}).second;
          });
        });
      }
    }

    // A processed function frees a buffer it owns after its last use, a call
    // included, since a callee never owns its arguments. It owns the buffers it
    // allocates or gets from a call, and none of its own arguments, so passing
    // on what can only be arguments is fine. An operand that may also be
    // another buffer (one side of an arith.select, or a value that cannot be
    // traced) is an error: when it is that buffer, it is freed twice.
    bool doubleFree = false;
    for (func::FuncOp func : processed) {
      func.walk([&](func::CallOp call) {
        bool reported = false;
        forEachFreedOperand(call, [&](unsigned index, Value operand,
                                      Operation *freer) {
          bool onlyArguments;
          getFunctionArgumentRoots(operand, func, &onlyArguments);
          if (reported || onlyArguments)
            return;
          InFlightDiagnostic diag = call.emitOpError();
          diag << "passes a buffer to '" << call.getCallee()
               << "', which frees its argument #" << index
               << ", but dhir-bufferize frees the buffers of '"
               << func.getName()
               << "' after their last use, a call included, so the buffer "
                  "would be freed twice: free it in one of the two functions";
          if (auto through = dyn_cast<func::CallOp>(freer))
            diag.attachNote(freer->getLoc())
                << "freed by its call to '" << through.getCallee() << "'";
          else
            diag.attachNote(freer->getLoc()) << "freed here";
          reported = doubleFree = true;
        });
      });
    }
    if (doubleFree)
      return signalPassFailure();

    SymbolTableCollection symbolTables;
    for (func::FuncOp func : processed) {
      if (failed(runPipeline(prepare, func)) ||
          failed(bufferization::deallocateBuffersOwnershipBased(
              func, bufferization::DeallocationOptions(), symbolTables)))
        return signalPassFailure();
    }

    if (failed(runPipeline(finish, module)))
      signalPassFailure();
  }

  OpPassManager prepare, finish;
};

/// Bufferizes a tensor-level module for DHIR: weights that are transposed are
/// transposed here, not at run time, function results become
/// trailing out-params (the calling convention of the generated C drivers),
/// and every buffer the module allocates is freed after its last use.
void buildDhirBufferizePipeline(OpPassManager &pm) {
  pm.addPass(dhir::createFoldConstantTransposesPass());
  bufferization::OneShotBufferizePassOptions bufferizeOptions;
  bufferizeOptions.bufferizeFunctionBoundaries = true;
  pm.addPass(bufferization::createOneShotBufferizePass(bufferizeOptions));
  bufferization::BufferResultsToOutParamsPassOptions outParamsOptions;
  outParamsOptions.modifyPublicFunctions = true;
  pm.addPass(
      bufferization::createBufferResultsToOutParamsPass(outParamsOptions));
  pm.addPass(std::make_unique<DeallocateBuffersPass>());
}

/// Warns about options of dhir-pipeline (or of the original interface, which
/// sets only the ones its command line gives) that only a stage that is not
/// selected reads, and which would otherwise be ignored silently.
void warnAboutIgnoredOptions(const DhirPipelineOptions &options) {
  auto warnUnless = [](bool stage, const llvm::cl::Option &option,
                       bool hasValue, StringRef stageName) {
    if (hasValue && !stage)
      llvm::errs() << "warning: " << option.ArgStr << " has no effect without "
                   << stageName << "\n";
  };
  bool makesLoops = options.linalgToDhir || options.lowerReplicate;
  warnUnless(makesLoops, options.taskParallelLoops,
             options.taskParallelLoops.hasValue(),
             "linalg-to-dhir or lower-replicate");
  warnUnless(
      makesLoops && options.taskParallelLoops, options.taskParallelMinWork,
      options.taskParallelMinWork.hasValue(),
      makesLoops ? "task-parallel-loops" : "linalg-to-dhir or lower-replicate");
  warnUnless(options.linalgToDhir, options.distributeMinWork,
             options.distributeMinWork.hasValue(), "linalg-to-dhir");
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

  if (options.affineToDhir) {
    pm.addPass(dhir::createConvertAffineToDhirPass());
    pm.addPass(createLowerAffinePass());
  }

  if (options.linalgToDhir) {
    dhir::ConvertLinalgToDhirPassOptions linalgOptions;
    linalgOptions.minWork = options.distributeMinWork;
    pm.addPass(dhir::createConvertLinalgToDhirPass(linalgOptions));
    if (options.taskParallelLoops) {
      pm.addPass(dhir::createParallelizeTasksPass(parallelOptions));
    }
    pm.addPass(createConvertLinalgToLoopsPass());
  }

  if (options.stdToDhir)
    pm.addPass(dhir::createConvertStdToDhirPass());
  if (options.lowerReplicate) {
    pm.addPass(dhir::createLowerReplicateOpPass());
    // It gives every task a parallel loop, however small.
    pm.addPass(dhir::createParallelizeTasksPass(parallelOptions));
  }
  if (options.lowerConverge)
    pm.addPass(dhir::createLowerConvergeOpPass());

  if (options.dhirToMpi) {
    pm.addPass(dhir::createSelectiveGPUConversionPass());
    dhir::ConvertDhirToMPIPassOptions mpiOptions;
    mpiOptions.emitMpiInit = options.emitMpiInit;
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

    // Multi-core tasks.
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
  PassRegistration<DeallocateBuffersPass>();
  PassPipelineRegistration<>(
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

llvm::cl::OptionCategory
    legacyCategory("Original interface: dhir-opt <input> <config.json> "
                   "[stage flags]",
                   "Stage flags select stages of dhir-pipeline after "
                   "attaching the cluster config's topology.");

llvm::cl::opt<bool> affineToDhir("affine-to-dhir",
                                 llvm::cl::desc("Convert affine loops to DHIR"),
                                 llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool>
    linalgToDhir("linalg-to-dhir",
                 llvm::cl::desc("Convert linalg ops to DHIR tasks"),
                 llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool>
    stdToDhir("std-to-dhir",
              llvm::cl::desc("Convert functions to dhir.schedule"),
              llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool>
    lowerReplicate("lower-replicate",
                   llvm::cl::desc("Lower dhir.replicate to tasks"),
                   llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool> lowerConverge("lower-converge",
                                  llvm::cl::desc("Lower dhir.converge"),
                                  llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool>
    dhirToMpi("dhir-to-mpi",
              llvm::cl::desc("Lower DHIR to MPI, OpenMP and GPU dialects"),
              llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool>
    lowerToLlvm("lower-to-llvm",
                llvm::cl::desc("Lower everything to the LLVM dialect"),
                llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool> emitMpiInit(
    "emit-mpi-init",
    llvm::cl::desc("Emit MPI_Init inside lowered schedule functions (by "
                   "default the caller initializes MPI)"),
    llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool> skipMpiInit(
    "skip-mpi-init",
    llvm::cl::desc("Do not emit MPI_Init inside lowered schedule functions "
                   "(the default; kept for existing command lines)"),
    llvm::cl::cat(legacyCategory));
llvm::cl::opt<bool> taskParallelLoops(
    "task-parallel-loops",
    llvm::cl::desc("With --linalg-to-dhir or --lower-replicate, run the loops "
                   "inside tasks on several OpenMP threads (default; =false: "
                   "sequential loops)"),
    llvm::cl::init(true), llvm::cl::cat(legacyCategory));
llvm::cl::opt<int64_t>
    taskParallelMinWork("task-parallel-min-work",
                        llvm::cl::desc(getTaskParallelMinWorkDesc()),
                        llvm::cl::cat(legacyCategory));
llvm::cl::opt<int64_t>
    distributeMinWork("distribute-min-work",
                      llvm::cl::desc(getDistributeMinWorkDesc()),
                      llvm::cl::cat(legacyCategory));
llvm::cl::opt<std::string>
    mpiImpl("mpi-impl",
            llvm::cl::desc("MPI implementation for lowering: openmpi or mpich "
                           "(default: the module's \"MPI:Implementation\" "
                           "DLTI entry, which lowering MPI ops needs)"),
            llvm::cl::cat(legacyCategory));

llvm::cl::opt<GpuBinaryFormat>
    gpuBinaryFormat("gpu-binary-format", DHIR_GPU_BINARY_FORMAT_DESC,
                    llvm::cl::init(GpuBinaryFormat::Isa),
                    DHIR_GPU_BINARY_FORMAT_VALUES,
                    llvm::cl::cat(legacyCategory));

llvm::cl::opt<bool> debugDepGraph(
    "debug-depgraph",
    llvm::cl::desc("Print dependency-graph, scheduling and dhir-to-mpi debug "
                   "logs (incl. DOT graph) to stderr"));

bool anyLegacyStageFlag() {
  return affineToDhir || linalgToDhir || stdToDhir || lowerReplicate ||
         lowerConverge || dhirToMpi || lowerToLlvm || emitMpiInit ||
         skipMpiInit || !mpiImpl.empty() ||
         taskParallelLoops.getNumOccurrences() ||
         taskParallelMinWork.getNumOccurrences() ||
         distributeMinWork.getNumOccurrences() ||
         gpuBinaryFormat.getNumOccurrences();
}

/// The pipeline for the original interface: attach the topology, then the
/// selected stages of dhir-pipeline.
void buildLegacyPipeline(OpPassManager &pm, StringRef config) {
  dhir::AttachTopologyPassOptions topologyOptions;
  topologyOptions.config = config.str();
  topologyOptions.mpiImpl = mpiImpl;
  pm.addPass(dhir::createAttachTopologyPass(topologyOptions));

  DhirPipelineOptions options;
  options.affineToDhir = affineToDhir;
  options.linalgToDhir = linalgToDhir;
  options.stdToDhir = stdToDhir;
  options.lowerReplicate = lowerReplicate;
  options.lowerConverge = lowerConverge;
  options.dhirToMpi = dhirToMpi;
  options.lowerToLlvm = lowerToLlvm;
  // Only those the command line gives, so that buildDhirPipeline can warn
  // about the ones whose stage is not selected. --skip-mpi-init asks for the
  // default, which holds without --dhir-to-mpi too.
  if (emitMpiInit)
    options.emitMpiInit = true;
  if (taskParallelLoops.getNumOccurrences())
    options.taskParallelLoops = taskParallelLoops;
  if (taskParallelMinWork.getNumOccurrences())
    options.taskParallelMinWork = taskParallelMinWork;
  if (distributeMinWork.getNumOccurrences())
    options.distributeMinWork = distributeMinWork;
  if (gpuBinaryFormat.getNumOccurrences())
    options.gpuBinaryFormat = gpuBinaryFormat;
  buildDhirPipeline(pm, options);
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
  bool legacyMode = !legacyConfig.empty();
  if (legacyMode || anyLegacyStageFlag()) {
    if (!legacyMode) {
      llvm::errs() << "error: stage flags need a cluster config: dhir-opt "
                      "<input> <config.json> [stage flags]\n";
      return EXIT_FAILURE;
    }
    if (emitMpiInit && skipMpiInit) {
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
    if (!llvm::sys::fs::exists(legacyConfig.getValue())) {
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
