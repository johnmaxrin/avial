// Run-time support for DHIR programs with GPU tasks, linked with
//   -ldhir_gpu -Wl,--wrap=mgpuModuleLoad,--wrap=mgpuModuleLoadJIT
//   -Wl,--wrap=mgpuModuleGetFunction,--wrap=mgpuModuleUnload
// ahead of MLIR's CUDA runtime wrappers (libmlir_cuda_runtime).
//
// The LLVM IR that MLIR makes for a gpu.binary loads the module in a global
// constructor, on every process. In a heterogeneous run, ranks on CPU nodes
// (CUDA_VISIBLE_DEVICES= on a GPU host, or a host without a GPU) must not call
// into CUDA at all, so the wrappers below only record the module and load it
// when a kernel is first looked up, which only ranks that run GPU tasks do.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void *__real_mgpuModuleLoad(void *data, size_t gpuBlobSize);
void *__real_mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize);
void *__real_mgpuModuleGetFunction(void *module, const char *name);
void __real_mgpuModuleUnload(void *module);

typedef struct {
  void *data;
  size_t size;
  int optLevel;
  int jit;      // PTX, which mgpuModuleLoadJIT compiles
  void *module; // the loaded module, once a kernel was looked up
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
  return m;
}

void *__wrap_mgpuModuleLoad(void *data, size_t gpuBlobSize) {
  return record(data, gpuBlobSize, 0, 0);
}

void *__wrap_mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize) {
  return record(data, assemblySize, optLevel, 1);
}

void *__wrap_mgpuModuleGetFunction(void *handle, const char *name) {
  LazyModule *m = handle;
  if (!m->module)
    m->module = m->jit ? __real_mgpuModuleLoadJIT(m->data, m->optLevel, m->size)
                       : __real_mgpuModuleLoad(m->data, m->size);
  return __real_mgpuModuleGetFunction(m->module, name);
}

void __wrap_mgpuModuleUnload(void *handle) {
  LazyModule *m = handle;
  if (m->module)
    __real_mgpuModuleUnload(m->module);
  free(m);
}
