// The device memory of DHIR programs with GPU tasks (libdhir_gpu): keeps
// buffers on the GPU between tasks and copies only what the other side needs.
//
// dhir-to-mpi calls these functions around whatever uses a buffer. A buffer is
// known by its host address, so two views of one buffer, or a buffer passed as
// two arguments, are the same data here. For each byte of a buffer that has a
// device copy, the runtime knows whether the device copy is current and whether
// it is newer than the host's.
//
// The environment variable DHIR_GPU_RESIDENCY selects what stays on the device:
//   none     only compiler-proved links between consecutive launches
//            (default)
//   weights  constants, which are copied once per process
//   all      constants, and the other buffers until the end of the call
// If the GPU has no memory left, data the current task does not use is freed:
// first constants, which are copied again when they are needed, then other
// buffers, copied back first; of each, what was used least recently first. If a
// task still does not fit, it gets only the parts of its buffers it uses, as
// with `none`. Only this process's data can be freed: where several processes
// share a GPU and its memory is short, `none` is the mode to use, as freed
// device memory otherwise stays with the process that had it.
//
// MLIR's CUDA wrappers print CUDA's error if a copy fails, but do not return
// it: the program goes on with wrong data, and with `weights` and `all` also in
// later calls, as the copy is not made again.
//
// The functions are for the one thread that runs the schedule. A task is
// announced by dhir_gpu_task_uses for each of its buffers, then gets their
// device copies from dhir_gpu_acquire, and ends with dhir_gpu_task_done.
// Between the first and the last of these, dhir_gpu_task_link and read-only
// host accesses are allowed before the first dhir_gpu_acquire.
#ifndef DHIR_GPU_MEMORY_H
#define DHIR_GPU_MEMORY_H

#include <stdint.h>

// How a task or the host uses the bytes it names.
//
// A task: READ, READ | WRITE or WRITE | OVERWRITE. WRITE alone is not allowed,
// as what the task leaves unwritten would come back as the device memory
// happened to be. CONSTANT goes only with READ alone; TEMPORARY with any;
// PAGEABLE with none.
// The host: READ, WRITE, READ | WRITE or WRITE | OVERWRITE, here WRITE alone
// means that some bytes may stay as they were. PAGEABLE goes with any WRITE;
// CONSTANT and TEMPORARY with none.
enum DhirGpuAccess {
  DHIR_GPU_READ = 1,
  DHIR_GPU_WRITE = 2,
  // With DHIR_GPU_WRITE: every byte is written.
  DHIR_GPU_OVERWRITE = 4,
  // A constant, which nothing writes while the program is loaded.
  DHIR_GPU_CONSTANT = 8,
  // The host memory is a temporary of the task, not worth keeping a copy of.
  DHIR_GPU_TEMPORARY = 16,
  // The program allocated the memory itself, so it is not pinned: CUDA has read
  // it when a copy to the device returns.
  DHIR_GPU_PAGEABLE = 32
};

#ifdef __cplusplus
extern "C" {
#endif

// Announces that the next GPU task uses the `bytes` bytes at `host`, which are
// part of the buffer [base, base + baseBytes).
void dhir_gpu_task_uses(void *base, int64_t baseBytes, void *host,
                        int64_t bytes, int32_t access);

// Optional lifetime of the preceding operand. The compiler has verified the
// same physical tile in consecutive launches in one rank arm. previous is
// the preceding launch's acquisition index (-1 for a fresh binding). For a
// nonempty tile it must name a retained slot of the same size. A discharged
// private result need never reach host memory. Cached constants and, in all
// mode, dense buffers can satisfy a link even after eviction.
void dhir_gpu_task_link(int32_t previous, int32_t retain, int32_t discharge);

// The device copy of what the task's dhir_gpu_task_uses number `index`, from 0,
// named; current if the task reads it. The pointer is valid until
// dhir_gpu_task_done. Null if that is 0 bytes.
void *dhir_gpu_acquire(int32_t index);

// After the task's kernels were launched: what the task writes is now newer on
// the device.
void dhir_gpu_task_done(void);

// Before the host uses the `bytes` bytes at `host`.
void dhir_gpu_host_access(void *host, int64_t bytes, int32_t access);

// Before the nodes exchange a region that node `owner` wrote, on node `me`:
// `owner` sends it to node 0 or, with `toAllNodes`, to every node. The region
// has no gaps: a node that receives it overwrites all of its bytes.
void dhir_gpu_before_exchange(void *host, int64_t bytes, int32_t owner,
                              int32_t me, int32_t toAllNodes);

// Copies `bytes` bytes from `src` to `dst`, which is part of the buffer
// [dstBase, dstBase + dstBaseBytes), on the device where the device has the
// newer contents.
void dhir_gpu_copy(void *dstBase, int64_t dstBaseBytes, void *dst, void *src,
                   int64_t bytes);

// Before the host sets the `bytes` bytes at `host`, which are part of the
// buffer [base, base + baseBytes), to a repeated 32-bit `value`: with
// DHIR_GPU_RESIDENCY=all, on a rank with a GPU that has room for the buffer,
// sets them there instead and returns 1; else 0, and the host has to.
int32_t dhir_gpu_fill(void *base, int64_t baseBytes, void *host, int64_t bytes,
                      int32_t value);

// Whether a copy of the `bytes` bytes at `host` to another buffer should be
// made by a GPU task: some of them are newer on the device, and all are there.
int32_t dhir_gpu_copies_on_device(void *host, int64_t bytes);

// Before the host frees the buffer at `host`: its contents are not needed.
void dhir_gpu_discard(void *host, int64_t bytes);

// At the end of a call, or before the host may use any memory: the host gets
// everything that is newer on the device, and only constants stay there.
void dhir_gpu_sync_host(void);

// Frees the device memory the current task does not use; 0 if there is none.
int32_t dhir_gpu_free_unused(void);

// Frees the device copies of constants: a program was unloaded, and others may
// come to lie at the same addresses.
void dhir_gpu_drop_constants(void);

// In dhirGpu.c: whether this process runs a node with GPUs.
int dhir_gpu_has_device(void);

// Defined by the mock GPU runtime (tests/tools/mock_gpu), to check the calls
// above; weak in libdhir_gpu.
//
// The host's copy is stale from now on (`stale`), or no longer is: it is about
// to be written.
void dhir_mock_gpu_host_stale(void *host, int64_t bytes, int stale);
// A task is about to read a device copy that should equal the host's.
void dhir_mock_gpu_check_current(void *device, void *host, int64_t bytes);
// The current task writes this device memory; null: the task is done.
void dhir_mock_gpu_task_writes(void *device, int64_t bytes);

#ifdef __cplusplus
}
#endif

#endif // DHIR_GPU_MEMORY_H
