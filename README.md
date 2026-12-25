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
The tests need `lit`, `FileCheck` and an MPI; `tests/linalg/README.md` describes them, and the larger ones that run whole models.

## Using `dhir-opt`
`dhir-opt` is an `mlir-opt` with DHIR's dialect and passes added: every upstream dialect and pass is available, and pipelines can mix them. One difference: MPI is lowered by DHIR's own `dhir-convert-mpi-to-llvm`, so `convert-to-llvm` leaves the `mpi` dialect alone. DHIR's pipeline needs the cluster's topology, which `dhir-attach-topology` reads from a system config (see `tests/configs`):

```sh
dhir-opt model.mlir --pass-pipeline='builtin.module(dhir-bufferize,
    dhir-attach-topology{config=cluster.json mpi-impl=openmpi},
    dhir-pipeline{linalg-to-dhir std-to-dhir dhir-to-mpi lower-to-llvm})' -o model.llvm.mlir
mlir-translate --mlir-to-llvmir model.llvm.mlir -o model.ll
```

`dhir-bufferize` turns tensors into buffers, once it has transposed the constant weights that the model transposes (`dhir-fold-constant-transposes`) and fused elementwise ops into the op that reads their result (`dhir-fuse-elementwise`), so that a batch norm's arithmetic and the ReLU after it are one task and one GPU kernel, not five. It fuses only where no element is computed twice and the ops are split along the same dimension as before; `dhir-bufferize{fuse-elementwise=false}` (`--dhir-bufferize=fuse-elementwise=false` in the original interface) turns it off. Function results become trailing memref arguments that the caller allocates, and every buffer the model allocates is freed after its last use, also on the GPU path, where dhir-to-mpi frees the temporary buffers it adds. DHIR's conversion does not support functions that return values, hence the out-parameters. Declared (external) functions keep their results, as memrefs, but a call that takes a buffer from one is an error: dhir-bufferize cannot know whether the caller owns it. A function that already frees its own buffers is left to do so, with a warning; the module's other functions still get their buffers freed, and one of them passing such a function a buffer it then frees, directly or through further calls, is an error (the buffer would be freed twice); passing on its own argument is fine, since the caller never frees that.

`linalg-to-dhir` splits an op over the nodes only where that saves more time than its messages take: a small op runs on one node, or on every node if they all have what it reads. What an op writes is sent to node 0, or to every node, only if a node there needs more of it than it wrote itself, so a chain of ops that each read the rows their node wrote sends nothing in between. `distribute-min-work=N` in `dhir-pipeline{...}` (`--distribute-min-work=N` in the original interface, `min-work` of `convert-linalg-to-dhir` on its own) is the work, counted as below, that a CPU node does in the time of one message (0: split every op that can be). The default, 32768, was measured on one machine, whose ranks share memory; between machines a message takes longer, and a larger value may be faster. On a cluster whose nodes all have GPUs, a message counts as 32 times as much work, as a GPU does about that much more in the same time; this factor is a rough estimate.

`linalg-to-dhir` lowers the linalg ops inside each task to parallel loops (`dhir-parallelize-tasks`), which on a CPU node `dhir-to-mpi` turns into OpenMP: the program must then be linked with `-fopenmp` (as `tests/tools/env.sh` does), and `OMP_NUM_THREADS` sets the threads per rank. `task-parallel-loops=false` in `dhir-pipeline{...}` (`--task-parallel-loops=false` in the original interface) keeps sequential loops, one thread per rank, with no OpenMP runtime. Loop nests with too little work to gain from threads are sequential either way, also in the tasks that `lower-replicate` makes from affine loops; `task-parallel-min-work=N` (`--task-parallel-min-work=N` in the original interface, `min-work` of `dhir-parallelize-tasks` on its own) sets, at compile time, the least work of a nest that gets threads: its iterations times the ops in its body (0: every nest). The default, 32768, comes from measurements on one 2-core machine with threads that spin while idle; `tests/tools/calibrate_min_work.py` repeats them on another. The long-term goal is to find the threshold on the target machine with such microbenchmarks, as part of tuning the cost model, instead of a fixed default.

On the linalg path, a task placed on a GPU node (any node whose `gpus` list is not empty) runs as a GPU kernel: its body becomes parallel loops, which `dhir-map-gpu-tasks` tiles into blocks of threads and dhir-to-mpi launches. By default, each task copies its inputs to the GPU and its outputs back. The environment variable `DHIR_GPU_RESIDENCY` makes `libdhir_gpu` keep data on the GPU (`tests/linalg/GPU_PERFORMANCE.md` has the times of each setting): with `weights`, the constants (the model's weights), which are then copied once per process; with `all`, also the tasks' buffers for the rest of the call, copying only what the other side needs: a task's input if the GPU does not have it yet, or the host or another node has changed it, and a task's output before the host uses it, another node gets it or the call ends. Copies between such buffers, and fills with one 32-bit value, are then made on the GPU as well. In every mode, if each node of a cluster with GPUs uses only its own share of a copied buffer's rows, it copies only those. `none` is the default. With `all`, a buffer takes its whole size on every GPU that uses a part of it. If the GPU has no memory left, data is freed, with a message: first constants, then other buffers, copied back first; of each, what was used least recently first. A rank cannot free what other ranks keep, so where several share a GPU whose memory is short, use `none`. mlp, resnet18 and transformer_block match PyTorch this way on Tesla T4s, with one GPU node, two GPU nodes (sharing a T4, and with one each), one node with two GPUs, and one GPU node plus two CPU nodes (`tools/colab`). After outlining the kernels, `dhir-check-device-access` checks that host code uses device buffers only through GPU copies, frees and kernel launches; with `task-parallel-loops=false`, a GPU task's loops would run on the host over device memory, and it reports an error.

GPU kernels are compiled for the architecture of the config's GPUs (their `arch`, such as `sm_61` for the Pascal GPUs of the cluster configs in `tests/configs`, or `sm_75` for a Tesla T4; all GPUs must share one, as a program embeds one binary). For sm_61 the PTX is PTX 5.0, which CUDA 9.0's `ptxas` and drivers accept (the CI job `sm61-cuda9.0` assembles it with CUDA 9.0's `ptxas`). `gpu-binary-format` (`--gpu-binary-format` in the original interface, also an option of `dhir-lower-to-llvm`) says how they are embedded: `isa` (the default) embeds PTX, which the CUDA driver compiles when the program loads it, so building needs no CUDA toolkit; `bin` (a cubin) and `fatbin` assemble it with the toolkit's `ptxas` at compile time (found through `CUDA_HOME` or `PATH`). Math functions in GPU tasks (`exp`, `erf`, `rsqrt`, ...) become calls to CUDA's libdevice, which `gpu-module-to-binary` links from the CUDA toolkit found through `CUDA_ROOT`, `CUDA_HOME` or `CUDA_PATH` (else the LLVM build's default); without one, compiling a GPU task that uses them is an error (`dhir-check-libdevice`). Programs with GPU tasks link `libdhir_gpu` with `-Wl,--wrap=mgpuModuleLoad,--wrap=mgpuModuleLoadJIT,--wrap=mgpuModuleGetFunction,--wrap=mgpuModuleUnload,--wrap=mgpuMemcpy,--wrap=mgpuStreamCreate,--wrap=mgpuStreamDestroy,--wrap=mgpuStreamSynchronize` (it loads GPU modules on first use, so ranks on CPU nodes never call into CUDA, manages the tasks' device memory, and reports copies and synchronizations to the profiler), then MLIR's CUDA runtime wrappers (`libmlir_cuda_runtime`) and the CUDA driver library (`-lcuda`), which `libdhir_gpu` calls too; `tests/tools/build_and_run_mpi.sh --gpu` does. If CUDA reports an error for a copy, a fill or while the host waits for the GPU, which is when errors of kernels show, the program stops. A program none of whose tasks runs on a GPU node needs none of these, also if the config has GPU nodes. To run on a GPU elsewhere (e.g. Colab's T4), see `tools/colab/COLAB.md`.

At run time, each rank is matched to a node of the cluster config with the same CPU architecture (`uname -m`) and GPU count. The GPU count is the number of NVIDIA PCI devices hwloc finds, limited to the number of entries in `CUDA_VISIBLE_DEVICES` when it is set (empty means none, and counting stops at a negative entry, so `CUDA_VISIBLE_DEVICES=-1` also means none): on a host with one GPU, `mpirun -np 1 -x CUDA_VISIBLE_DEVICES=0 ./prog : -np 2 -x CUDA_VISIBLE_DEVICES= ./prog` runs one rank on a GPU node and two on CPU nodes. Ubuntu 26.04's Open MPI (5.0.10) segfaults on any MPMD (`:`) launch; there, set the variable per rank instead: `mpirun -np 3 bash -c 'if (( OMPI_COMM_WORLD_RANK > 0 )); then export CUDA_VISIBLE_DEVICES=; fi; exec "$@"' bash ./prog`. `DHIR_FAKE_GPU_COUNT=N` replaces hwloc's count; it is for testing only (a GPU config on a host without NVIDIA hardware, under the mock GPU runtime in `tests/tools/mock_gpu`).

A node with several GPUs gets one rank per GPU: `gpus` lists them all (`world_size` still counts the node once), and the program is run with as many ranks on that node, each of which must see all of its GPUs (so do not give each rank one with `CUDA_VISIBLE_DEVICES`). Several such nodes can share a host if the ranks of each see only its GPUs. For two nodes with two GPUs each, that is `mpirun -np 4 --map-by ppr:2:node ./prog` with Open MPI. The ranks of a node take its GPUs in the order of their ranks. The compiler sees each GPU as a node of its own, named `<node>:gpu0`, `<node>:gpu1` and so on, so `cost` is that of one GPU, not of the whole node, and the work is split, and results are exchanged, between two GPUs of a node as between nodes. Each rank has its own copy of the program's data in host memory. The ranks of a node also share its cores: set `OMP_NUM_THREADS` to at most the cores of a node divided by its ranks. If a launcher gives each rank a single GPU, as Slurm does with `--gpus-per-task=1`, list every GPU as a node with one GPU instead.

A rank on a GPU node then checks that its GPU can run the program's kernels, and stops the job with an error that names both architectures if it cannot. Kernels embedded as PTX (`isa`, and `fatbin`, which has both) run on GPUs of their `arch` and later ones, a cubin (`bin`) only on those of the same major version: one for `sm_61` runs on an `sm_62`, but not on an `sm_75`.

The order of the nodes in the config matters: an op that is neither split nor run by every node runs on the first one, which also has the results at the end. List the fastest node first, for example a GPU node before the CPU nodes.

`dhir-pipeline` runs the stages it is given in a fixed order (affine-to-dhir, linalg-to-dhir, std-to-dhir, lower-replicate, lower-converge, dhir-to-mpi, lower-to-llvm); the passes behind each stage can also be run on their own (`dhir-opt --help` lists DHIR's own as `convert-*-to-dhir`, `convert-dhir-to-mpi` and `dhir-*`; the stages also use upstream passes, and `--dump-pass-pipeline` shows every pass a `dhir-pipeline{...}` runs).

The original interface still works: its stage flags select the same stages, after `dhir-attach-topology`, and it takes no other passes, so its input must already be bufferized, with results as out-parameters. Unlike the pass pipeline form, it accepts ops from unregistered dialects, as the driver always did. The lowered functions do not call `MPI_Init`: the program that calls them initializes (and finalizes) MPI, as MPI allows `MPI_Init` only once per process. For a function that should initialize MPI itself, pass `--emit-mpi-init`, which in a pass pipeline is `dhir-pipeline{... emit-mpi-init=true}`; `--skip-mpi-init`, the old way to ask for the default, is still accepted:

```sh
dhir-opt model.bufferized.mlir cluster.json --mpi-impl=openmpi --linalg-to-dhir --std-to-dhir --dhir-to-mpi --lower-to-llvm
```
