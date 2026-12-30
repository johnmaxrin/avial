<p><img src="https://raw.githubusercontent.com/johnmaxrin/avial/gh-pages/favicon.png" width="64"/></p>
<h1>DHIR : An MLIR Dialect for Distributed Heterogeneous Computing</h1>

DHIR is a compiler infrastructure built using MLIR that enables efficient execution of programs across distributed and heterogeneous computing systems (CPU, GPU, cluster). DHIR introduces a novel task-centric intermediate representation (IR) where tasks are first-class citizens, capturing their parallelism, device targets, and interdependencies. 
## 🚧 Project Status  
![Current Focus](https://img.shields.io/badge/Current_Focus-Topology_Aware_Optimizations-blue) <br>
![Next Release](https://img.shields.io/badge/Next_Release-Multicore_+_GPU_+_Topology_Aware_Scheduling-white) <br>
![GitHub last commit](https://img.shields.io/github/last-commit/johnmaxrin/avial?color=teal)<br>
![Open Issues](https://img.shields.io/github/issues-raw/johnmaxrin/avial?label=issues)  


## Why is parallel programming hard?

Parallel programming is notoriously difficult. Developers must reason about concurrency, memory consistency, synchronization, and performance optimization, all of which are challenging even in a single-threaded environment. The situation is further complicated by the fragmented nature of parallel programming frameworks: multicore CPUs are commonly programmed using POSIX threads or OpenMP, distributed memory systems use MPI, and accelerators like GPUs are typically programmed using CUDA, OpenCL, or OpenACC. Each of these paradigms comes with its own abstractions and programming idioms.

> _In parallel programming, you need to think about how and where your code runs, not just what it does._

Unifying these paradigms into a single coherent programming or compilation model is non-trivial due to fundamental differences in their memory models, synchronization semantics, and communication mechanisms. While there have been commendable efforts at unifying heterogeneous computing within a node. Such as OpenCL, OpenACC, and more recently Mojo. There is a noticeable gap when it comes to extending these unifications across distributed environments. The gap remains largely due to the complexity of distributed computing: issues such as explicit data movement between the nodes and network topology cannot be abstracted away as easily.

## Why DHIR Is Unique?

While MLIR includes dialects like omp for shared-memory parallelism and gpu for targeting accelerators such as CUDA or ROCm, there is currently no dialect that provides a unified abstraction for distributed heterogeneous computing, that is, for clusters of nodes with diverse compute units like CPUs and GPUs.

The `mpi` dialect in MLIR offers low-level building blocks that reflect traditional MPI operations (e.g., `send`, `recv`, `bcast`). However, it requires the programmer to manage rank assignments, data partitioning, topology awareness, and task scheduling manually. This is error-prone and non-trivial, especially as system complexity scales.

Our dialect builds on top of the MPI dialect, But raises the level of abstraction. Users express what computation needs to be performed and whether it should run on a CPU or GPU, without worrying about the underlying distributed communication or resource allocation. 

> _This dialect bridges the gap between `device` and `cluster` level parallelism, making it an MLIR dialect that can target distributed heterogeneous systems._

## The `CodeDrop` Approach
In  high-performance computing environments, applications often contain a mix of compute regions. Some better suited for multicore CPUs, others for GPUs. Traditionally, orchestrating these different parts involves complex code: different frameworks (e.g., OpenMP, CUDA, MPI), manual device management, and tedious boilerplate. The CodeDrop approach introduces a task-oriented, declarative model that streamlines this process:
> _Drop your computation. Declare the target. Let the dialect take care of the rest._

Here's how it works in practice:
- Wrap your compute region inside a TaskOp. This region can contain operations from any dialect whether it's affine loops, linalg ops, or custom dialects.
- Attach a targetOp to specify where the task should execute. e.g., cpu or gpu.
- Let the Dialect Handle the Rest
  - Automatically schedules tasks to the right hardware
  - Inserts necessary MPI coordination
  - Lowers the task to the different backend (e.g., LLVM, CUDA, ROCm)
  - Handles device setup and data movement

Thanks to the `CodeDrop` approach, integrating the DHIR dialect into existing compiler pipelines is both trivial and non-intrusive. The process begins by identifying performance-critical regions such as loops, compute kernels, or math-heavy operations regardless of which dialect they're written in. These regions are then wrapped in a TaskOp. That’s it. From there, DHIR takes full control, automatically lowering tasks to the appropriate execution backends including MPI for distributed execution and ultimately to LLVM IR.

This approach not only simplifies integration but also scales easily across heterogeneous and distributed environments. Whether running on a single multicore CPU or across a CPU-GPU cluster with MPI, DHIR ensures consistent handling of task distribution and coordination.

## Building and testing
```sh
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DMLIR_DIR=... -DLLVM_DIR=...
ninja -C build dhir-opt      # the compiler
ninja -C build check-dhir    # the compiler's tests and small programs run under MPI
```
The tests need `lit`, `FileCheck`, `not`, `count`, `split-file` and an MPI; `tests/linalg/README.md` describes them, and the larger ones that run whole models.

## Using `dhir-opt`
`dhir-opt` registers DHIR alongside the upstream MLIR dialects and passes. Pipelines can mix them. DHIR's own `dhir-convert-mpi-to-llvm` lowers MPI, so `convert-to-llvm` leaves the `mpi` dialect alone. Use `dhir-attach-topology` to read the cluster's [system config and optional calibration data](tests/configs/README.md).

```sh
dhir-opt model.mlir --pass-pipeline='builtin.module(dhir-bufferize,
    dhir-attach-topology{config=cluster.json mpi-impl=openmpi},
    dhir-pipeline{linalg-to-dhir std-to-dhir dhir-to-mpi lower-to-llvm})' -o model.llvm.mlir
mlir-translate --mlir-to-llvmir model.llvm.mlir -o model.ll
```

`dhir-bufferize` turns tensors into buffers, once it has transposed the constant weights that the model transposes (`dhir-fold-constant-transposes`) and fused elementwise ops into the op that reads their result (`dhir-fuse-elementwise`), so that a batch norm's arithmetic and the ReLU after it are one task and one GPU kernel, not five. It fuses only where no element is computed twice and the ops are split along the same dimension as before; `dhir-bufferize{fuse-elementwise=false}` (`--dhir-bufferize=fuse-elementwise=false` in the original interface) turns it off. Function results become trailing memref arguments that the caller allocates, and every buffer the model allocates is freed after its last use, also on the GPU path, where dhir-to-mpi frees the temporary buffers it adds. DHIR's conversion does not support functions that return values, hence the out-parameters. Declared (external) functions keep their results, as memrefs, but a call that takes a buffer from one is an error: dhir-bufferize cannot know whether the caller owns it. A function that already frees its own buffers is left to do so, with a warning; the module's other functions still get their buffers freed, and one of them passing such a function a buffer it then frees, directly or through further calls, is an error (the buffer would be freed twice); passing on its own argument is fine, since the caller never frees that.

The shared placement search compares the work saved by splitting with the cost of supplying inputs and delivering results. It considers individual operations, chains and moving the remaining eligible splits together to logical node zero. A small operation can run on one node or on every node with common inputs. Ties keep a legal split. When each reader needs only the region its node produced, the intermediate stays local. A compatible batch cut can follow a private transpose, matrix multiply, bias and reshape across changes in axis.

`distribute-min-work=N` in `dhir-pipeline{...}` (`--distribute-min-work=N` in the original interface, `min-work` on `convert-linalg-to-dhir`) sets the CPU work estimated to take as long as one message. The default of 32768 comes from a single shared-memory machine. On an all-GPU topology the backend counts MPI and entry transfers at 32 times this rate, a rough estimate of relative throughput. Mixed configurations use the configured relative costs. Zero forces legal splits.

`linalg-to-dhir` lowers the linalg ops inside each task to parallel loops (`dhir-parallelize-tasks`), which on a CPU node `dhir-to-mpi` turns into OpenMP: the program must then be linked with `-fopenmp` (as `tests/tools/env.sh` does), and `OMP_NUM_THREADS` sets the threads per rank. `task-parallel-loops=false` in `dhir-pipeline{...}` (`--task-parallel-loops=false` in the original interface) keeps sequential loops, one thread per rank, with no OpenMP runtime. The backend applies the same granularity test to mapped loops, rows, axis partitions and private histogram updates. Small bands stay sequential within each owner. A distributed integer reduction combines each private result with the original seed once on logical node zero. The private histogram option requires independent ordinary writes and a checked scratch bound. `task-parallel-min-work=N` (`--task-parallel-min-work=N` in the original interface, `min-work` of `dhir-parallelize-tasks` on its own) sets, at compile time, the least work of a nest that gets threads: its iterations times the ops in its body (0: every nest). The default, 32768, comes from measurements on one 2-core machine with threads that spin while idle; `tests/tools/calibrate_min_work.py` repeats them on another. The long-term goal is to find the threshold on the target machine with such microbenchmarks, as part of tuning the cost model, instead of a fixed default.

DHIR splits a reduction across ranks only for supported exact integer combiners. **Floating-point reduction axes stay local**, even with `--distribute-min-work=0`. For example, ranks can compute different rows of a floating-point matrix product. Each output element still has one owner that folds the full K dimension in order.

A task placed on a GPU node runs as a GPU kernel. `dhir-map-gpu-tasks` maps parallel loops to blocks and threads. Before emission the shared schedule planner checks device bindings, read and overwrite coverage, packing, and the lifetime of each exact tile. Consecutive launches in the same rank arm can share a tile in every residency mode. Host observations, MPI exchanges, incompatible views and uncertain writes constrain reuse. Caller-visible results reach the host before return. The ownership trace shows planned bindings and transfers. The runtime can satisfy a planned read from an already current device copy.

`DHIR_GPU_RESIDENCY` controls additional caching in `libdhir_gpu`. The default `none` keeps only the exact tiles linked by the compiler. With `weights` the runtime also caches immutable constants across calls. With `all` it tracks which bytes of other buffers are current on the device until the call ends. It can perform copies and 32-bit fills there, synchronizing with host and MPI accesses as needed. In every mode a proved row-local copy moves only the owning rank’s rows. With `all` each GPU can allocate a whole buffer even if it uses only part of it. Under memory pressure the runtime first evicts unused constants, then other buffers in least-recently-used order, copying back newer data. A task can fall back to just the regions it uses. Ranks cannot evict each other’s allocations, so `none` is useful when sharing a memory-constrained GPU.

For a nonempty tile linked to a previous launch, the runtime checks that
the named operand was retained with the same byte count. A missing or
wrong-sized slot is fatal because the producer may have skipped host
write-back. A cached slot can still use the cache or reload after eviction.
The [device planner](analysis/devicePlan.cc) verifies that the two bindings
refer to the same physical tile and that each retained slot has one consumer.

After outlining, `dhir-check-device-access` checks that host code uses device memory only through the supported runtime operations and kernel launches. Disabling `task-parallel-loops` on a GPU task would put device loads on the host and is diagnosed. See `tools/colab/COLAB.md` for GPU checks and `tests/linalg/GPU_PERFORMANCE.md` for earlier measurements.

GPU kernels are compiled for the architecture of the config's GPUs (their `arch`, such as `sm_61` for the Pascal GPUs of the cluster configs in `tests/configs`, or `sm_75` for a Tesla T4; all GPUs must share one, as a program embeds one binary). For sm_61 the PTX is PTX 5.0, which CUDA 9.0's `ptxas` and drivers accept (the CI job `sm61-cuda9.0` assembles it with CUDA 9.0's `ptxas`). `gpu-binary-format` (`--gpu-binary-format` in the original interface, also an option of `dhir-lower-to-llvm`) says how they are embedded: `isa` (the default) embeds PTX, which the CUDA driver compiles when the program loads it, so building needs no CUDA toolkit; `bin` (a cubin) and `fatbin` assemble it with the toolkit's `ptxas` at compile time (found through `CUDA_HOME` or `PATH`). Math functions in GPU tasks (`exp`, `erf`, `rsqrt`, ...) become calls to CUDA's libdevice, which `gpu-module-to-binary` links from the CUDA toolkit found through `CUDA_ROOT`, `CUDA_HOME` or `CUDA_PATH` (else the LLVM build's default); without one, compiling a GPU task that uses them is an error (`dhir-check-libdevice`). Programs with GPU tasks link `libdhir_gpu` with `-Wl,--wrap=mgpuModuleLoad,--wrap=mgpuModuleLoadJIT,--wrap=mgpuModuleGetFunction,--wrap=mgpuModuleUnload,--wrap=mgpuMemcpy,--wrap=mgpuStreamCreate,--wrap=mgpuStreamDestroy,--wrap=mgpuStreamSynchronize` (it loads GPU modules on first use, so ranks on CPU nodes never call into CUDA, manages the tasks' device memory, and reports copies and synchronizations to the profiler), then MLIR's CUDA runtime wrappers (`libmlir_cuda_runtime`) and the CUDA driver library (`-lcuda`), which `libdhir_gpu` calls too; `tests/tools/build_and_run_mpi.sh --gpu` does. If CUDA reports an error for a copy, a fill or while the host waits for the GPU, which is when errors of kernels show, the program stops. A program none of whose tasks runs on a GPU node needs none of these, also if the config has GPU nodes. To run on a GPU elsewhere (e.g. Colab's T4), see `tools/colab/COLAB.md`.

At run time, each rank is matched to a node of the cluster config with the same CPU architecture (`uname -m`) and GPU count. The GPU count is the number of NVIDIA PCI devices hwloc finds, limited to the number of entries in `CUDA_VISIBLE_DEVICES` when it is set (empty means none, and counting stops at a negative entry, so `CUDA_VISIBLE_DEVICES=-1` also means none): on a host with one GPU, `mpirun -np 1 -x CUDA_VISIBLE_DEVICES=0 ./prog : -np 2 -x CUDA_VISIBLE_DEVICES= ./prog` runs one rank on a GPU node and two on CPU nodes. Ubuntu 26.04's Open MPI (5.0.10) segfaults on any MPMD (`:`) launch; there, set the variable per rank instead: `mpirun -np 3 bash -c 'if (( OMPI_COMM_WORLD_RANK > 0 )); then export CUDA_VISIBLE_DEVICES=; fi; exec "$@"' bash ./prog`. `DHIR_FAKE_GPU_COUNT=N` replaces hwloc's count; it is for testing only (a GPU config on a host without NVIDIA hardware, under the mock GPU runtime in `tests/tools/mock_gpu`).

A node with several GPUs gets one rank per GPU: `gpus` lists them all (`world_size` still counts the node once), and the program is run with as many ranks on that node, each of which must see all of its GPUs (so do not give each rank one with `CUDA_VISIBLE_DEVICES`). Several such nodes can share a host if the ranks of each see only its GPUs. For two nodes with two GPUs each, that is `mpirun -np 4 --map-by ppr:2:node ./prog` with Open MPI. The ranks of a node take its GPUs in the order of their ranks. The compiler sees each GPU as a node of its own, named `<node>:gpu0`, `<node>:gpu1` and so on, so `cost` is that of one GPU, not of the whole node, and the work is split, and results are exchanged, between two GPUs of a node as between nodes. Each rank has its own copy of the program's data in host memory. The ranks of a node also share its cores: set `OMP_NUM_THREADS` to at most the cores of a node divided by its ranks. If a launcher gives each rank a single GPU, as Slurm does with `--gpus-per-task=1`, list every GPU as a node with one GPU instead.

A rank on a GPU node then checks that its GPU can run the program's kernels, and stops the job with an error that names both architectures if it cannot. Kernels embedded as PTX (`isa`, and `fatbin`, which has both) run on GPUs of their `arch` and later ones, a cubin (`bin`) only on those of the same major version: one for `sm_61` runs on an `sm_62`, but not on an `sm_75`.

### Schedule inputs and results

**Read complete caller-visible results on logical node zero** after the call.
This is the first configured node (its first GPU if there are several). MPI
rank 0 owns the results when it matches that node, as in the homogeneous
CPU configs. If the first node requires a GPU and only rank 1 sees one,
rank 1 owns the results. Other ranks may have only their own slices.
The final barrier synchronizes ranks without broadcasting outputs.
The [frontend driver](frontends/README.md#inputs-and-results-across-ranks)
shows how to check results on the mapped root.

All ranks enter a schedule collectively with matching integer and index
arguments and logical buffer sizes. Local addresses, strides, offsets and
alias relationships may differ. Distributed reads of entry buffers use
logical node zero's contents. The compiler also broadcasts directly captured
f32 and f64 arguments for remote tasks and can deliver a scalar load at its
original site. Serial reads use local storage. These deliveries alone cannot
establish that ranks follow the same control flow.

Use `%x: memref<64xf32> {dhir.replicated}` only if the caller initializes
every logical element identically on every rank at entry. The schedule
verifier checks the unit attribute and ranked memref type. **The runtime
does not compare contents**. DHIR may omit an input broadcast, so a false
promise can silently change results. A possible overlapping write, even
through another argument or view, invalidates the promise for affected
reads. The compiler must then establish how to supply the new value.
The attribute promises neither disjoint storage nor delivery of later writes
to all ranks. See the [alias and entry-buffer tests](tests/shared/compile/entry_buffers.mlir).

### Placement and lowering

`dhir-pipeline` runs the stages it is given in a fixed order (affine-to-dhir, linalg-to-dhir, std-to-dhir, lower-replicate, lower-converge, dhir-to-mpi, lower-to-llvm); the passes behind each stage can also be run on their own (`dhir-opt --help` lists DHIR's own as `convert-*-to-dhir`, `convert-dhir-to-mpi` and `dhir-*`; the stages also use upstream passes, and `--dump-pass-pipeline` shows every pass a `dhir-pipeline{...}` runs).

When both source stages are enabled, placement considers structured maps and loop bands together before lowering either representation. Standalone stages restrict discovery to their enabled operations. The other operations still contribute reads, writes and control. Use `--print-distribution-decisions` for placement and `--print-ownership` with `--dhir-to-mpi` for the checked transfers.

On multi-node targets, look for `warning: DHIR distribution fallback` when a kernel unexpectedly stops splitting. The warning names the source operation, its final placement and the failed check. **Logical node 0** runs a whole task on the first configured node, whose MPI rank depends on the runtime mapping. **Ordered execution** preserves the source computation in place. A note points to the input buffer when the compiler cannot prove that peers can obtain its contents.

Warnings cover failed control, scalar, access, alias, input availability and transfer checks. They appear after source selection verifies, including any retry after a rejected entry guard. A successful alternative, a runtime guard with a valid distributed arm, a cost-only decision or an intentional all-node initializer produces no fallback warning. Use `--distribute-min-work=0` to investigate a cost decision. For regression tests, MLIR's `--verify-diagnostics` checks both missing and unexpected warnings.

Placement charges a full entry buffer broadcast when a split first needs that version on a peer. Readers can share a snapshot until its lifetime ends. The search also tries moving chains with a shared input together. A current `dhir.replicated` promise or a covering producer can remove the entry charge. In `--print-distribution-decisions`, `entry-broadcasts` and `entry-work` attribute each estimated snapshot to its first selected peer reader. The `transfers` estimate includes the full entry cost.

Entry traffic can change placement only when the entire candidate group, including loop repetitions, costs less than one message startup. Even then, moving off a split must win at half the estimated entry cost, both with and without the GPU staging estimate. This sensitivity check protects close calls on uncalibrated networks. Existing result delivery costs still apply. Use `--distribute-min-work=0` to force legal splits independently of these estimates. Common initializers such as constant fills still run on every rank.

A host copy between root tasks can run on logical node zero when the planner proves its source and destination private and its destination read only by root tasks. A caller-visible copy still executes on every rank. An in-place GPU update that reads a retained private tile and fully replaces it can take responsibility for its write-back. Host observers, overlapping reads through other bindings and explicit delivery requirements still constrain reuse.

For a static CPU split, a read at `x + k` with a unit-step inner fold `0 <= k < K` can use an input window. A tile writing `[l,h)` reads `[l,h+K-1)`. The planner checks the actual subviews again when importing a checkpoint. A single private producer with complete slabs can send just the missing rows before a consumer runs. Height slices across multiple channels use strided MPI transfers, including final assembly on root. A full reader, an uncertain write or a sender too narrow for its neighbor requires a different placement or full publication. An independent batch split needs no spatial exchange. The `[window]` lines in `--print-ownership` show the producer group, output slot, first consumer, logical node, axis and directional depths.

Checkpoints retain explicit per-output publication requests. Generated `localOutputs` waive immediate publication only. Schedule import still checks actual task bodies, observers, escapes and caller visibility. Generated replicates use `dhir.infer_delivery` with `dhir.partition_axes` or `dhir.node_zero` when required. The older `dhir.cpu_shard` tag remains readable.

Generated convergence regions carry `dhir.observe_exit` through lower-replicate. A unit marker requires every destination on all ranks. A boolean array gives one flag per write operand in order. Lower-converge emits `dhir.observe` for the true slots. Only fields written exclusively by axis-partitioned groups can get a false flag during generation. Their delivery still follows actual readers, explicit task requests and caller visibility. Only unmarked legacy convergence uses the highest replicate ID convention.

The original interface still works: its stage flags select the same stages, after `dhir-attach-topology`, and it takes no other passes, so its input must already be bufferized, with results as out-parameters. Unlike the pass pipeline form, it accepts ops from unregistered dialects, as the driver always did. The lowered functions do not call `MPI_Init`: the program that calls them initializes (and finalizes) MPI, as MPI allows `MPI_Init` only once per process. For a function that should initialize MPI itself, pass `--emit-mpi-init`, which in a pass pipeline is `dhir-pipeline{... emit-mpi-init=true}`; `--skip-mpi-init`, the old way to ask for the default, is still accepted:

```sh
dhir-opt model.bufferized.mlir cluster.json --mpi-impl=openmpi --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm
```

### CPU loops and benchmarks

For an affine or SCF kernel with a two-node CPU configuration, run

```sh
dhir-opt tests/bench/polybench/atax.mlir tests/configs/system_config_2_cpu.json \
  --mpi-impl=openmpi --affine-to-dhir --std-to-dhir --lower-replicate \
  --lower-converge --dhir-to-mpi --lower-to-llvm -o atax.llvm.mlir
```

Use `--mpi-impl=mpich` with an MPICH runtime and launcher. The caller
initializes MPI before calling the generated function. A guarded CPU entry
checks argument ranges on every rank and uses a collective vote before
choosing distributed work or the original ordered loops. The vote includes
argument pairs needed for loop fission or interchange even when those
loops stay serial and only an unrelated loop is distributed.

Counted-loop uplift, integer histogram privatization and local worksharing
are enabled for eligible CPU loops. Disable them individually with
`--uplift-while-to-for=false`, `--local-histogram=false` and
`--local-workshare=false`. Advanced CPU tasks retain their loop structure
until communication planning finishes. The experimental
`--profitability-fallback` policy is opt-in.

Use `--print-ownership` for transfer decisions and `--dhir-comm-report`
for communication sites before LLVM lowering. The [legality tests](tests/legality/README.md)
include a runtime comparison of stencil traffic. The [benchmark instructions](tests/TEST_README.md#adding-new-tests)
cover the full-size inputs, which live separately from the small lit cases.
The [CPU backend workflow and plan columns](tests/legality/README.md#cpu-backend-workflow)
explain the per-kernel checks in CI.

### Inspecting CPU decisions

To estimate the work of a bufferized kernel without compiling an executable, run

```sh
dhir-opt tests/bench/polybench/gemm.mlir tests/configs/system_config_2_cpu.json \
  --dhir-omp-cost-model-report --dhir-omp-threads=8 \
  --dhir-omp-l1-bytes=32768 --dhir-omp-llc-bytes=31457280 -o /dev/null
```

`--dhir-omp-cost-model-report` runs loop selection even without
`--affine-to-dhir`. It reports before affine lowering and schedule formation.
Look on stderr for `OMPCOSTMODEL_NEST` records and an `OMPCOSTMODEL` summary
with work, traffic, team entries and `predicted_seconds`. A guarded kernel
can have separate `arm=then` and `arm=else` reports. `uncalibrated` means
rates or bandwidth are missing. `status=INVALID` gives the reason the model
could not analyze the kernel.

The three overrides above apply only to the report. Each setting uses the
first available value in this order — a positive command-line override,
the [profile](tests/configs/README.md#optional-calibration) for logical
node zero, the machine default, then host detection. Zero skips the override.
Negative values are errors. Set `OMP_NUM_THREADS` separately at run time.
Use `--print-uplift` with loop selection to see why a counted `scf.while`
was accepted or refused. It requires uplift to be enabled.

### Standalone passes

Use these with the MLIR pass interface, without a positional config or
stage flags. For example, this pipeline runs selection and reports the
selected IR without lowering it further.

```sh
dhir-opt tests/bench/polybench/gemm.mlir --pass-pipeline='builtin.module(
  dhir-attach-topology{config=tests/configs/system_config_2_cpu.json},
  dhir-uplift-while-to-for{print-decisions},
  convert-affine-to-dhir,
  dhir-report-omp-cost{threads=8 l1-bytes=32768 llc-bytes=31457280})' -o /dev/null
```

| Pass or pass option | When to use it |
|---|---|
| `dhir-uplift-while-to-for{print-decisions}` | Before selection, raise proved counted timestep loops to `scf.for`. Skips GPU topologies and functions with symbol users, Linalg or DHIR operations. |
| `convert-affine-to-dhir{include-mapped}` | With topology attached, consider bufferized Linalg indexing maps alongside affine and SCF loops. Off by default. The pipeline enables it when selecting loops together with `linalg-to-dhir`. The standalone pass defaults to `min-work=0`. |
| `dhir-report-omp-cost` | Inspect the current `func.func` bodies. Run after selection for the same report as the driver. It performs no selection itself. |
| `dhir-local-workshare{print-decisions}` | Retile eligible host `scf.parallel` bands within a shard. Normally runs after communication planning and GPU outlining, before `convert-scf-to-openmp`. Use `--print-local-workshare-decisions` in the driver. |
| `dhir-convert-mpi-to-llvm{strided-point-to-point}` | Opt in for hand-written `mpi.send` and `mpi.recv` operations. A layout without proven contiguity then uses `dhir_comm_strided` in `libdhir_runtime`, with a checked ranked host descriptor and 64-bit indices. Contiguous transfers and collectives are unchanged. |

The MPI pass option defaults to false. DHIR's schedule emitter already marks
its point-to-point transfers with `dhir.strided`. For an [unmarked column
slice](tests/manual/mpi_noncontig.mlir), try
`dhir-opt tests/manual/mpi_noncontig.mlir --dhir-convert-mpi-to-llvm=strided-point-to-point`.
Without the option the statically noncontiguous send is rejected.

### Resuming saved DHIR tasks

The operand segments of `dhir.task` are inputs, outputs, actual buffers and
runtime endpoints. To migrate a task from the three-segment format, append a
zero to its segment sizes. For example, change
`operandSegmentSizes = array<i32: 1, 2, 2>` to
`operandSegmentSizes = array<i32: 1, 2, 2, 0>`. Keep the body arguments as
inputs followed by outputs. This change applies only to tasks.

An advanced shard can instead supply two index operands for its half-open
interval and one `outputPartitionDims` axis per output. In that case
`outRanges = array<i64: 0, 0>` is a placeholder. Ordinary whole-view tasks
keep `partitioned = false` and an empty endpoint segment.

To save a checkpoint, stop after `--lower-replicate` and leave the
worksharing options at their defaults. Resume with the same topology,
`--lower-converge --dhir-to-mpi --lower-to-llvm` and the matching MPI
implementation. Regenerate any older intermediates containing private
`dhir.bcast` or `dhir.allgatherv` operations from the task checkpoint or
original source. The compiler now emits calls into the mapped MPI runtime.

The following unit attributes describe generated local code. Preserve them
when inspecting or round-tripping IR. In particular, explicitly requesting
`--local-workshare` when stopping at `--lower-replicate` can rewrite the
loops early for inspection. Save the default checkpoint for resumption.

| Marker | Meaning |
|---|---|
| `dhir.local_cpu_region` | A CPU parallel loop or rank branch. Local worksharing also recognizes CPU task bodies and excludes GPU code. |
| `dhir.local_workshare_general_guard` | An `scf.if` checks memory, bounds and available work. Its fallback keeps the original loop. |
| `dhir.local_workshare_general`, `dhir.local_column_tile` | The new parallel worker loop and its optional inner column tile. Worksharing skips already guarded or rewritten bands. |
| `dhir.local_workshare_optimized` | The pass rewrote at least one band in this module. The guard still decides which path runs. |
| `dhir.local_histogram_guard` | The integer scatter checks bounds and combined scratch space before privatizing. Otherwise it runs the original updates. |
| `dhir.local_histogram_private` | A scratch allocation with identity-initialized rows for independent updates. A local fold merges the rows into the node's partial result. |
