// DHIR passes. Pass arguments follow MLIR's convention (convert-<from>-to-<to>,
// dhir-<action>) so they stay distinct from the stage flags of dhir-opt's
// original interface (--affine-to-dhir, --dhir-to-mpi, ...), which select
// stages of the dhir-pipeline in main.cc rather than single passes.

include "mlir/Pass/PassBase.td"

def AttachTopologyPass : Pass<"dhir-attach-topology", "::mlir::ModuleOp"> {
  let summary = "Attach a cluster topology from a system config to the module";
  let description = [{
    Reads a system config JSON (see tests/configs) and stores the nodes listed
    in its cluster.node_ids, in that order, as the `dhir.target_devices` module
    attribute (replacing any it had), which the DHIR conversions use to
    partition work. A node with several GPUs becomes one entry per GPU, named
    <node>:gpu<i>. `mpi-impl` sets the "MPI:Implementation" DLTI entry that
    selects the MPI ABI during lowering; without it an existing entry is kept.
  }];
  let options = [
    Option<"config", "config", "std::string", "\"\"",
           "Path of the system config JSON file (required)">,
    Option<"mpiImpl", "mpi-impl", "std::string", "\"\"",
           "MPI implementation to lower for: openmpi or mpich">
  ];
  // DhirDialect verifies the dhir.target_devices it attaches.
  let dependentDialects = ["mlir::DLTIDialect", "mlir::dhir::DhirDialect"];
}

def StripMPIImplementationPass
    : Pass<"dhir-strip-mpi-dlti", "::mlir::ModuleOp"> {
  let summary = "Remove the MPI:Implementation DLTI entry after MPI lowering";
  let description = [{
    mlir-translate rejects data layout keys it does not know, so this removes
    the entry that selects the MPI ABI, keeping the other entries. The MPI
    lowering reads the entry, so MPI ops that are left are an error.
  }];
  let dependentDialects = ["mlir::DLTIDialect"];
}

def ConvertDhirToMPIPass : Pass<"convert-dhir-to-mpi", "::mlir::ModuleOp"> {
  let summary = "Lower dhir.schedule to a function that runs its tasks on the "
                "cluster's ranks, communicating with MPI";
  let description = [{
    Needs the cluster's devices (dhir-attach-topology). DHIR ops outside a
    dhir.schedule are an error. The program that calls the lowered function
    initializes MPI, unless `emit-mpi-init` is set: MPI_Init may be called
    only once, so a function called twice must not call it. The lowered
    function never finalizes MPI, even with `emit-mpi-init`: the caller calls
    MPI_Finalize once, after its last call (a function that finalized could
    not be called again).
  }];

  let options = [
    Option<"commReport", "comm-report", "bool", "false", "Report communication before LLVM lowering">,
    Option<"printOwnership", "print-ownership", "bool", "false", "Explain ownership and halo transfers">,
    Option<"emitMpiInit", "emit-mpi-init", "bool", "false",
           "Emit MPI_Init inside lowered schedule functions (by default the "
           "caller initializes MPI)">
  ];

  // What the lowered function is built from: scf/arith/memref/func/mpi for
  // the rank logic, LLVM for the runtime topology and the device memory of GPU
  // tasks, gpu for mapping the copies that the device makes to threads (math
  // and cf for the task bodies it clones).
  let dependentDialects = ["mlir::dhir::DhirDialect", "mlir::gpu::GPUDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::arith::ArithDialect", "mlir::scf::SCFDialect",
                           "mlir::func::FuncDialect", "mlir::mpi::MPIDialect",
                           "mlir::math::MathDialect",
                           "mlir::cf::ControlFlowDialect",
                           "mlir::LLVM::LLVMDialect"];
}

def ConvertStdToDhirPass : Pass<"convert-std-to-dhir", "::mlir::ModuleOp"> {
  let summary = "Convert func.func to dhir.schedule";
  let description = [{
    Only functions that hold DHIR ops are converted, and those must not return
    values: return them through memref arguments. dhir-to-mpi makes a schedule
    a collective function, which every rank must call; the others, and
    declarations, are left as they are.
  }];

  let dependentDialects = ["mlir::dhir::DhirDialect", 
  "::mlir::scf::SCFDialect", "::mlir::memref::MemRefDialect", "mlir::arith::ArithDialect", "mlir::LLVM::LLVMDialect", "mlir::func::FuncDialect", "mlir::mpi::MPIDialect", "mlir::DLTIDialect"];

}


def ConvertAffineToDhirPass : Pass<"convert-affine-to-dhir", "::mlir::ModuleOp"> {
  let summary = "Select affine and SCF loops for DHIR, optionally with mapped kernels";
  let description = [{
    Discover independent bands before lowering affine expressions. When
    include-mapped is set, rank mapped and explicit loop kernels together.
    Wrappers preserve the chosen geometry and placement across stage stops.
  }];

  let dependentDialects = ["mlir::dhir::DhirDialect", 
  "mlir::affine::AffineDialect", "mlir::DLTIDialect", "mlir::scf::SCFDialect", "mlir::memref::MemRefDialect", "mlir::mpi::MPIDialect", "mlir::arith::ArithDialect"];
  let options = [
    Option<"printBands", "print-band-decisions", "bool", "false", "Explain affine band permutations">,
    Option<"includeMapped", "include-mapped", "bool", "false", "Include Linalg indexing maps in the same search">,
    Option<"minWork", "min-work", "int64_t", "0", "Work per inter-node message, zero requests legal splits">,
    Option<"profitability", "profitability-fallback", "bool", "false", "Keep unprofitable CPU shards local">,
    Option<"printDistribution", "print-distribution-decisions", "bool", "false", "Explain distribution decisions">
  ];

}

// Measured; see the pass's description.
defvar defaultDistributeMinWork = "32768";

def ConvertLinalgToDhirPass : Pass<"convert-linalg-to-dhir", "::mlir::ModuleOp"> {
  let summary = "Split linalg ops on memrefs into dhir.tasks across the "
                "cluster's devices";
  let description = [{
    A task on a GPU node gets the GPU's target; dhir-map-gpu-tasks and
    dhir-to-mpi turn its body into a GPU kernel.

    The shared placement search projects candidate slices to estimate
    communication. Generated tasks have no completion-time publication
    request. Schedule import independently reconstructs every read and exit.

    An op is split over the nodes, or runs on node 0 alone, or, outside loops
    and if it uses only what every node can compute, on every node (large ops
    only on clusters without GPUs): whichever costs least, counting its work and
    the messages for what it writes and reads. An op whose rows cannot be sent,
    as its output has gaps, runs on node 0 if they would have to be. Work is
    counted as by dhir-parallelize-tasks. A message costs `min-work`, and as
    much again for every 32 KiB that a node receives. On a cluster whose nodes
    all have GPUs, both count 32 times as much, as a GPU does about that much
    more work in the same time.

    The default comes from measurements on one 2-core machine with
    Open MPI 5, where the ranks share memory: a
    collective of up to 4 KiB takes 0.5 to 2 us on two ranks and 0.6 to 3.4 us
    on four, and one of 1 MiB 45 to 240 us on four, while an addition of 32768
    units of work takes 3 us. Messages between machines are slower, which was
    not measured, so on a cluster the default is probably too low: it splits
    ops that would run faster on one node. What node 0 has at the end does not
    depend on it; the other nodes may have less of an argument that an op
    writes.
  }];

  let options = [
    Option<"minWork", "min-work", "int64_t", defaultDistributeMinWork,
           !strconcat("The work that a CPU node does in the time of one message "
                      "between the nodes; an op is split if that saves more than its "
                      "messages cost (0: every op that can be split is; "
                      "default: ", defaultDistributeMinWork, ")")>,
    Option<"profitability", "profitability-fallback", "bool", "false", "Keep unprofitable CPU shards local">,
    Option<"printDistribution", "print-distribution-decisions", "bool", "false", "Explain distribution decisions">
  ];
  let dependentDialects = ["mlir::dhir::DhirDialect", "mlir::linalg::LinalgDialect"];
}

def FoldConstantTransposesPass
    : Pass<"dhir-fold-constant-transposes", "::mlir::ModuleOp"> {
  let summary = "Transpose constant tensors at compile time";
  let description = [{
    Replaces a linalg.transpose (or a linalg.generic that only permutes
    dimensions) of a constant with the transposed constant, on tensors.
    torch-mlir transposes the weight of every linear layer, which would
    otherwise be done by every rank on every call. Unlike upstream's
    populateConstantFoldLinalgOperations, this also folds dense_resource
    constants, which is how torch-mlir writes weights.

    A constant with another use is left alone: the program would hold it
    twice. So are elements that are not a whole number of bytes (i1).
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

def FuseElementwisePass : Pass<"dhir-fuse-elementwise", "::mlir::ModuleOp"> {
  let summary = "Fuse elementwise linalg ops into the op that reads their result";
  let description = [{
    Every linalg op becomes tasks of its own, and on a GPU node a kernel of its
    own with its own copies to and from the device. torch-mlir writes most
    scalar operations as an op each: a batch norm that is followed by a ReLU
    subtracts the mean, multiplies twice, adds the bias and takes the maximum in
    five. This pass, on tensors, moves the body of an elementwise op into the op
    that reads its result.

    Unlike upstream's linalg-fuse-elementwise-ops, it neither adds work nor
    changes the dimension along which ops are split over the nodes. It fuses an
    op only if
    - nothing else reads its result, and the reader reads each element once: an
      op fused into a matmul or a broadcast would compute its elements again in
      each iteration that reads them;
    - both ops are split along the same dimension of that result, or neither can
      be split. Otherwise the fused op would need rows of the other nodes that
      the two ops did not, or run on one node;
    - its body has only arith and math ops and linalg.index.

    It does not move reshapes past linalg ops to fuse more, as upstream's pass
    does: that can leave a smaller dimension to split (the batch of an attention
    op instead of its batch times heads).
  }];
  let dependentDialects = ["mlir::linalg::LinalgDialect",
                           "mlir::tensor::TensorDialect"];
}

def DeallocateBuffersPass
    : Pass<"dhir-deallocate-buffers", "::mlir::ModuleOp"> {
  let summary = "Free every buffer the module allocates (buffer-deallocation-"
                "pipeline, per function), rejecting buffers whose owner is "
                "unknown";
  let description = [{
    The last step of dhir-bufferize: frees every buffer the module allocates
    after its last use, once it has checked that the module's buffers can all
    be given an owner. It is buffer-deallocation-pipeline, run function by
    function: a function that frees buffers itself (memref.dealloc, which that
    pipeline rejects) is left to do so, with a warning, and the module's other
    functions are still processed.

    A call that takes a buffer from a declared function is an error, as nothing
    says who owns the buffer. So is passing a buffer to a function that frees
    it, if the caller is processed and the buffer may be anything but one of
    the caller's own arguments: the caller would free it again after the call.
  }];
  // Those of ownership-based-buffer-deallocation; the pass adds those of the
  // pipelines it runs.
  let dependentDialects = ["mlir::bufferization::BufferizationDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect",
                           "mlir::scf::SCFDialect"];
}

// Measured by tests/tools/calibrate_min_work.py; see the pass's description.
defvar defaultMinWork = "32768";

def ParallelizeTasksPass : Pass<"dhir-parallelize-tasks", "::mlir::ModuleOp"> {
  let summary = "Lower the linalg ops inside dhir.tasks to parallel loops";
  let description = [{
    Lowers each linalg op inside a dhir.task to loops: its parallel iterators
    become an scf.parallel, its reduction iterators scf.for inside it, so
    scf-to-openmp later runs the task's iterations on several threads. Each
    output element is still reduced in order by one thread, so results do
    not change. In tasks on nodes without GPUs, an scf.parallel nested in
    another (a reduction between parallel iterators) becomes scf.for, so that
    only the outermost loop gets an OpenMP team. Linalg ops outside tasks are
    left to linalg-to-loops: the dependence graph expects non-task loops to
    be scf.for.

    In tasks on nodes without GPUs, an op whose parallel loop nest does less
    than `min-work` work is left to linalg-to-loops too, as starting threads
    would take longer than they save. The work is the product of the trip counts
    of the loops from the first parallel iterator inwards, times the number of
    ops in the body (the loads of its operands are not counted), where a math
    function (math.exp, ...) counts as 16;
    dynamic shapes and bodies with loops count as large. In a larger nest, only
    the outermost dimensions that are needed for enough iterations to share out
    stay parallel, and the others become scf.for, which is vectorized where a
    collapsed OpenMP loop is not.

    The same threshold holds for the scf.parallel loops that a task on a node
    without GPUs already has, such as those that dhir-lower-replicate makes from
    affine loops, but not for ones with reductions: a smaller one becomes
    scf.for, with the scf.parallel loops inside it. The loops inside it count
    with their trip counts, and as large only if those are not constant.

    With `parallel-loops=false`, linalg ops are left to linalg-to-loops, and
    those scf.parallel loops become scf.for whatever their work.

    The threshold is set at compile time: with this option, or with
    task-parallel-min-work of dhir-pipeline and dhir-opt's original interface.
    Its default comes from measurements on one 2-core machine, with
    kernels compiled at -O2 and two threads, each on
    a core of its own, that spin while idle (OMP_WAIT_POLICY=active). It is the
    least power of two at which copies, additions, math.exp and matmuls all
    gain: an addition of this much work takes 2.4 us instead of 3.0, a matmul
    4.4 instead of 7.8, while with half of it neither gains anything from the
    second thread. Threads that sleep while idle take about 8 us to start, which pays
    only from four (math.exp, matmul) to eight times (copies, additions) this
    much work. tests/tools/calibrate_min_work.py repeats the measurements. The
    long-term goal is to find the threshold on the target machine with such
    microbenchmarks, as part of tuning the cost model, instead of a fixed
    default.
  }];
  let options = [
    Option<"minWork", "min-work", "int64_t", defaultMinWork,
           !strconcat("Least work of a loop nest that runs on several OpenMP "
                      "threads: its iterations times the ops in its body, a "
                      "math function counting as 16 (0: every nest; default: ",
                      defaultMinWork, ")")>,
    Option<"parallelLoops", "parallel-loops", "bool", "true",
           "Lower to loops that run on several OpenMP threads; if false, make "
           "the parallel loops that tasks have already sequential">
  ];
  let dependentDialects = ["mlir::scf::SCFDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect"];
}

def LowerReplicateOpPass : Pass<"dhir-lower-replicate", "::mlir::ModuleOp">
{
  let options = [
    Option<"minimumWork", "min-work", "int64_t", defaultMinWork,
           "Least local work for a private integer update">,
    Option<"localHistogram", "local-histogram", "bool", "true", "Privatize exact integer scatters">
  ];
  let summary = "Lower dhir.replicate to one dhir.task per node, sized by "
                "cost";
  let dependentDialects = ["mlir::dhir::DhirDialect", "mlir::math::MathDialect",
                           "mlir::scf::SCFDialect", "mlir::arith::ArithDialect",
                           "mlir::memref::MemRefDialect"];
}


def LowerConvergeOpPass : Pass<"dhir-lower-converge", "::mlir::ModuleOp">
{
  let summary = "Inline dhir.converge and preserve per-output exit observations "
                "or legacy highest-ID broadcast obligations";
  let dependentDialects = ["mlir::dhir::DhirDialect"];
}

def SelectiveGPUConversionPass
    : Pass<"dhir-map-gpu-tasks", "::mlir::ModuleOp"> {
  let summary = "Map the scf.parallel loops of GPU-targeted dhir.tasks to GPU "
                "processors";
  // The mapping attributes belong to the GPU dialect, which the input need
  // not have loaded; normalizing a loop's bounds and steps before tiling
  // creates affine.apply and arith ops.
  let dependentDialects = ["mlir::gpu::GPUDialect",
                           "mlir::affine::AffineDialect",
                           "mlir::arith::ArithDialect"];
}

def AttachGpuTargetPass : Pass<"dhir-attach-gpu-target", "::mlir::ModuleOp"> {
  let summary = "Attach an NVVM target for the cluster's GPU architecture to "
                "each gpu.module";
  let description = [{
    Reads the "gpu_arch" entries of the nodes in dhir.target_devices that
    have GPUs and gives every gpu.module without a target an #nvvm.target
    for that architecture (sm_<number>). The program embeds one GPU binary,
    so GPUs of different architectures are an error. Without any "gpu_arch"
    entry (hand-written specs), the chip is sm_61.
  }];
  let dependentDialects = ["mlir::NVVM::NVVMDialect"];
}

def CheckDeviceAccessPass
    : Pass<"dhir-check-device-access", "::mlir::ModuleOp"> {
  let summary = "Check that host code uses device buffers only through GPU "
                "copies, frees and kernel launches";
  let description = [{
    Follows every buffer from gpu.alloc or, marked dhir.device_memory, from
    the runtime library, through views of it (ops with ViewLikeOpInterface),
    outside device code (gpu.launch bodies and
    gpu.modules). Its uses there must be gpu.memcpy, gpu.memset, gpu.dealloc,
    gpu.launch_func operands or memref.dim; any other op (a load, a store, a
    copy, a linalg op, a call or return the buffer escapes through) would
    make the host access device memory, and is an error. Conversely, every
    memref operand of a gpu.launch_func must be such a buffer or a view of
    one, or the kernel would access host memory. Run it after
    gpu-kernel-outlining.
  }];
}

def CheckLibdevicePass : Pass<"dhir-check-libdevice", "::mlir::ModuleOp"> {
  let summary = "Check that libdevice is there for GPU kernels that call its "
                "math functions";
  let description = [{
    The NVVM lowering turns math ops in GPU kernels into calls to libdevice
    (__nv_expf, ...), which gpu-module-to-binary links from the CUDA toolkit
    that NVVM::getCUDAToolkitPath names (CUDA_ROOT, CUDA_HOME, CUDA_PATH or
    the build's default). Without it, the calls stay undefined in the PTX and
    the program fails only when the CUDA driver loads it, so this pass makes
    that an error at compile time. Run it before gpu-module-to-binary.
  }];
}

def LowerMPIDialectToLLVMPass
    : Pass<"dhir-convert-mpi-to-llvm", "::mlir::ModuleOp"> {
  let options = [Option<"strided", "strided-point-to-point", "bool", "false", "Allow checked strided MPI sends and receives">];
  let summary = "Lower the mpi dialect, and memref ops, to LLVM with DHIR's "
                "MPI lowering";
  let description = [{
    MPI handles are constants of the MPI implementation the module's
    "MPI:Implementation" DLTI entry names ("OpenMPI" or "MPICH"); MPI ops in a
    module without one are an error. Applies the finalize-memref-to-llvm
    patterns too.
  }];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def LowerRemainingMathToLibmPass
    : Pass<"dhir-lower-math-to-libm", "::mlir::ModuleOp"> {
  let summary = "Lower math ops to libm calls; run after convert-to-llvm to "
                "catch the ones it leaves";
  let description = [{
    Converts every math op it finds, so it is meant to run after
    convert-to-llvm, which lowers the math ops that map to LLVM intrinsics.
    The ones left, such as math.erf (from GELU), become calls to libm. Unlike
    convert-math-to-libm this does not fold the rest of the module, so modules
    without such ops are left unchanged.

    The calls are func.call (llvm.call to a libm function the module already
    has as an llvm.func), and a vector op is unrolled into one call per
    element, assembled with vector.extract and vector.insert, so
    convert-to-llvm has to run again afterwards. Math ops that libm has no
    function for (math.ipowi), on scalable vectors or tensors, or in a
    gpu.module are errors.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::func::FuncDialect",
                           "mlir::vector::VectorDialect"];
}

def WrapAssertsPass : Pass<"dhir-wrap-asserts", "::mlir::ModuleOp"> {
  let summary = "Move each cf.assert in a single-block region into an "
                "scf.execute_region, so that it can be lowered to LLVM";
  let description = [{
    Lowering cf.assert splits its block: it becomes a conditional branch to a
    block that aborts. gpu-to-llvm applies every loaded dialect's to-LLVM
    patterns, cf's included, while scf.for bodies (from linalg-to-loops) and
    memref.alloca_scope regions (from scf-to-openmp), which hold a single
    block, are still there; torch-mlir's index bounds checks are asserts in
    such loops. Running scf-to-cf earlier is no fix, as an alloca_scope has to
    be lowered before the loops inside it are.

    This pass moves each cf.assert whose region holds a single block into an
    scf.execute_region, whose region may have any number of blocks and which
    scf-to-cf inlines later. Modules without such asserts are left unchanged.
  }];
  let dependentDialects = ["mlir::scf::SCFDialect"];
}

def OMPCostModelReportPass : Pass<"dhir-report-omp-cost", "::mlir::ModuleOp"> {
  let summary = "Report affine CPU workload and cache traffic before lowering";
  let options = [
    Option<"threads", "threads", "int", "0", "OpenMP team size">,
    Option<"l1Bytes", "l1-bytes", "int64_t", "0", "L1 data capacity in bytes">,
    Option<"llcBytes", "llc-bytes", "int64_t", "0", "Last-level cache capacity in bytes">
  ];
  let dependentDialects = ["mlir::dhir::DhirDialect", "mlir::affine::AffineDialect",
                           "mlir::func::FuncDialect", "mlir::scf::SCFDialect"];
}

def UpliftWhileToForPass : Pass<"dhir-uplift-while-to-for", "::mlir::ModuleOp"> {
  let summary = "Raise counted scf.while timestep loops to scf.for";
  let options = [Option<"printDecisions", "print-decisions", "bool", "false",
                        "Report loop uplift decisions">];
  let dependentDialects = ["mlir::affine::AffineDialect", "mlir::arith::ArithDialect",
                           "mlir::scf::SCFDialect", "mlir::memref::MemRefDialect"];
}

def LocalWorksharePass : Pass<"dhir-local-workshare", "::mlir::ModuleOp"> {
  let summary = "Share independent CPU rows within each MPI shard";
  let options = [Option<"printDecisions", "print-decisions", "bool", "false",
                        "Report local worksharing decisions">];
  let dependentDialects = ["mlir::dhir::DhirDialect", "mlir::arith::ArithDialect",
                           "mlir::scf::SCFDialect", "mlir::memref::MemRefDialect"];
}
