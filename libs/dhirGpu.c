// Run-time support for DHIR programs with GPU tasks, linked with
//   -ldhir_gpu -Wl,--wrap=mgpuModuleLoad,--wrap=mgpuModuleLoadJIT
//   -Wl,--wrap=mgpuModuleGetFunction,--wrap=mgpuModuleUnload
//   -Wl,--wrap=mgpuMemcpy,--wrap=mgpuStreamSynchronize
// ahead of MLIR's CUDA runtime wrappers (libmlir_cuda_runtime).
//
// The LLVM IR that MLIR makes for a gpu.binary loads the module in a global
// constructor, on every process. In a heterogeneous run, ranks on CPU nodes
// (CUDA_VISIBLE_DEVICES= on a GPU host, or a host without a GPU) must not call
// into CUDA at all, so the wrappers below only record the module and load it
// when a kernel is first looked up, which only ranks that run GPU tasks do.
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void *__real_mgpuModuleLoad(void *data, size_t gpuBlobSize);
void *__real_mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize);
void *__real_mgpuModuleGetFunction(void *module, const char *name);
void __real_mgpuModuleUnload(void *module);
void __real_mgpuMemcpy(void *dst, void *src, size_t sizeBytes, void *stream);
void __real_mgpuStreamSynchronize(void *stream);

// The PMPI profiler (libdhir_profile), when linked: it fills its GPU columns
// from these.
void dhir_prof_gpu_memcpy(double ms) __attribute__((weak));
void dhir_prof_gpu_sync(double ms) __attribute__((weak));

typedef struct {
  void *data;
  size_t size;
  int optLevel;
  int jit;              // PTX, which mgpuModuleLoadJIT compiles
  void *module;         // the loaded module, once a kernel was looked up
  pthread_mutex_t lock; // guards `module`
} LazyModule;

static void *record(void *data, size_t size, int optLevel, int jit) {
  LazyModule *m = calloc(1, sizeof *m);
  if (!m) {
    fputs("dhir_gpu: out of memory\n", stderr);
    abort();
  }
  m->data = data;
  m->size = size;
  m->optLevel = optLevel;
  m->jit = jit;
  pthread_mutex_init(&m->lock, NULL);
  return m;
}

void *__wrap_mgpuModuleLoad(void *data, size_t gpuBlobSize) {
  return record(data, gpuBlobSize, 0, 0);
}

void *__wrap_mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize) {
  return record(data, assemblySize, optLevel, 1);
}

// Loads the module the first time. If that fails, the program ends: a rank
// whose tasks need the GPU cannot go on, and the CUDA wrappers only print the
// error. The module has no name of its own, so the message gives the kernel
// asked for. The lock is still held then, so no other thread tries again.
void *__wrap_mgpuModuleGetFunction(void *handle, const char *name) {
  LazyModule *m = handle;
  pthread_mutex_lock(&m->lock);
  if (!m->module) {
    m->module = m->jit ? __real_mgpuModuleLoadJIT(m->data, m->optLevel, m->size)
                       : __real_mgpuModuleLoad(m->data, m->size);
    if (!m->module) {
      fprintf(stderr,
              "dhir_gpu: cannot load the GPU module with kernel '%s' (%zu "
              "bytes of %s)\n",
              name, m->size, m->jit ? "PTX" : "GPU binary");
      abort();
    }
  }
  void *module = m->module;
  pthread_mutex_unlock(&m->lock);
  return __real_mgpuModuleGetFunction(module, name);
}

void __wrap_mgpuModuleUnload(void *handle) {
  LazyModule *m = handle;
  if (m->module)
    __real_mgpuModuleUnload(m->module);
  pthread_mutex_destroy(&m->lock);
  free(m);
}

// For the profiler: this program's GPU calls are reported.
int dhir_gpu_linked(void) { return 1; }

static double nowMs(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// Copies are asynchronous on their stream. When profiling, each copy is timed
// until its stream is synchronized, so the GPU memcpy column holds the copy's
// time, and for a copy that follows a kernel launch on the stream, as a task's
// copy back does, the kernel's too. The generated code's own synchronization at
// the end of the task then has little left to wait for.
void __wrap_mgpuMemcpy(void *dst, void *src, size_t sizeBytes, void *stream) {
  if (!dhir_prof_gpu_memcpy) {
    __real_mgpuMemcpy(dst, src, sizeBytes, stream);
    return;
  }
  double start = nowMs();
  __real_mgpuMemcpy(dst, src, sizeBytes, stream);
  __real_mgpuStreamSynchronize(stream);
  dhir_prof_gpu_memcpy(nowMs() - start);
}

void __wrap_mgpuStreamSynchronize(void *stream) {
  if (!dhir_prof_gpu_sync) {
    __real_mgpuStreamSynchronize(stream);
    return;
  }
  double start = nowMs();
  __real_mgpuStreamSynchronize(stream);
  dhir_prof_gpu_sync(nowMs() - start);
}
