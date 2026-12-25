// Run-time support for DHIR programs with GPU tasks, linked with
//   -ldhir_gpu -Wl,--wrap=mgpuModuleLoad,--wrap=mgpuModuleLoadJIT
//   -Wl,--wrap=mgpuModuleGetFunction,--wrap=mgpuModuleUnload
//   -Wl,--wrap=mgpuMemcpy,--wrap=mgpuStreamCreate
//   -Wl,--wrap=mgpuStreamDestroy,--wrap=mgpuStreamSynchronize
// ahead of MLIR's CUDA runtime wrappers (libmlir_cuda_runtime).
//
// The LLVM IR that MLIR makes for a gpu.binary loads the module in a global
// constructor, on every process. In a heterogeneous run, ranks on CPU nodes
// (CUDA_VISIBLE_DEVICES= on a GPU host, or a host without a GPU) must not call
// into CUDA at all, so the wrappers below only record the module and load it
// when a kernel is first looked up, which only ranks that run GPU tasks do.
// Before that, buildRankNodeMaps (libs/runtimeHardwareMapping.cc) gives each
// rank on a GPU node its GPU and has it check that this can run the modules.
//
// dhirGpuMemory.c has the device memory and the wrappers for copies and
// streams.
#include "dhirGpuMemory.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The CUDA driver's, whose handles and results are ints. No CUDA header is
// needed to build this library.
int cuInit(unsigned flags);
int cuDeviceGet(int *device, int ordinal);
int cuDeviceGetAttribute(int *value, int attribute, int device);
int cuDevicePrimaryCtxGetState(int device, unsigned *flags, int *active);
enum { COMPUTE_CAPABILITY_MAJOR = 75, COMPUTE_CAPABILITY_MINOR = 76 };

void mgpuSetDefaultDevice(int32_t device);
void *__real_mgpuStreamCreate(void);
void __real_mgpuStreamDestroy(void *stream);
void *__real_mgpuModuleLoad(void *data, size_t gpuBlobSize);
void *__real_mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize);
void *__real_mgpuModuleGetFunction(void *module, const char *name);
void __real_mgpuModuleUnload(void *module);

// Not linked in without generated code that uses it.
#pragma weak dhir_gpu_drop_constants
#pragma weak dhir_gpu_free_unused

typedef struct LazyModule {
  void *data;
  size_t size;
  int optLevel;
  int jit;                 // PTX, which mgpuModuleLoadJIT compiles
  void *module;            // the loaded module, once a kernel was looked up
  pthread_mutex_t lock;    // guards `module`
  struct LazyModule *next; // in `modules`
} LazyModule;

static LazyModule *modules; // Those recorded and not unloaded
static pthread_mutex_t modulesLock = PTHREAD_MUTEX_INITIALIZER;

static int device; // Of those this process sees; see dhir_gpu_use_device
static int hasDevice;

static uint32_t read32(const char *p) {
  uint32_t value;
  memcpy(&value, p, sizeof value);
  return value;
}

// Compute capabilities are numbers here as in sm_<number>: 61 is 6.1.
//
// PTX runs on its capability and all later ones, as the driver compiles it for
// the GPU it finds; machine code only on later ones of the same major version.
static int runsPtx(int built, int gpu) { return gpu >= built; }
static int runsMachineCode(int built, int gpu) {
  return gpu >= built && gpu / 10 == built / 10;
}

// The capability in the PTX's first .target directive; 0 if there is none.
static int capabilityOfPtx(const char *ptx, size_t size) {
  static const char directive[] = ".target";
  size_t length = sizeof directive - 1;
  for (size_t i = 0; i + length < size; i++) {
    if ((i && ptx[i - 1] != '\n') || memcmp(ptx + i, directive, length))
      continue;
    i += length;
    while (i < size && (ptx[i] == ' ' || ptx[i] == '\t'))
      i++;
    if (i + 3 >= size || memcmp(ptx + i, "sm_", 3))
      return 0;
    int capability = 0;
    for (i += 3; i < size && ptx[i] >= '0' && ptx[i] <= '9'; i++)
      if (capability < 1000)
        capability = 10 * capability + (ptx[i] - '0');
    return capability;
  }
  return 0;
}

// Whether a GPU of capability `gpu` can run the module, as far as its header
// says. *built is what the module was built for, or 0 if that is unknown.
static int canRun(const LazyModule *m, int gpu, int *built) {
  const char *data = m->data;
  size_t size = m->size;
  *built = 0;
  if (m->jit) {
    *built = capabilityOfPtx(data, size);
    return !*built || runsPtx(*built, gpu);
  }
  // Machine code, an ELF file: its flags (at byte 48) have the capability in
  // the lowest byte or, from ABI version 8 (byte 8) on, in the one above it.
  if (size >= 52 && !memcmp(data, "\177ELF", 4)) {
    *built = (read32(data + 48) >> (data[8] >= 8 ? 8 : 0)) & 0xff;
    return !*built || runsMachineCode(*built, gpu);
  }
  // A fat binary: a header of 16 bytes, then entries of PTX (kind 1) and
  // machine code (kind 2), of which the driver takes one that runs. Each has
  // its kind at byte 0, the size of its own header at byte 4 and of what
  // follows that at byte 8, and its capability at byte 28.
  if (size < 16 || read32(data) != 0xba55ed50)
    return 1;
  for (size_t at = 16; at + 32 <= size;) {
    int kind = read32(data + at) & 0xffff;
    int capability = (int)read32(data + at + 28);
    if ((kind != 1 && kind != 2) || !capability ||
        (kind == 1 ? runsPtx : runsMachineCode)(capability, gpu)) {
      *built = 0;
      return 1;
    }
    *built = capability;
    uint64_t rest;
    memcpy(&rest, data + at + 8, sizeof rest);
    uint32_t header = read32(data + at + 4);
    if (header < 32 || header > size - at || rest > size - at - header) {
      *built = 0; // Entries that cannot be read may run.
      return 1;
    }
    at += header + rest;
  }
  return !*built;
}

// The capability of the GPU. 0 after an error, which is printed.
static int queryCapability(int *capability) {
  int handle, major, minor;
  const char *call = "cuInit";
  int error = cuInit(0);
  if (!error) {
    call = "cuDeviceGet";
    error = cuDeviceGet(&handle, device);
  }
  if (!error) {
    call = "cuDeviceGetAttribute";
    error = cuDeviceGetAttribute(&major, COMPUTE_CAPABILITY_MAJOR, handle);
  }
  if (!error)
    error = cuDeviceGetAttribute(&minor, COMPUTE_CAPABILITY_MINOR, handle);
  if (error) {
    fprintf(stderr,
            "dhir_gpu: cannot read the compute capability of GPU %d: %s failed "
            "with CUDA error %d\n",
            device, call, error);
    return 0;
  }
  *capability = 10 * major + minor;
  return 1;
}

// Whether the GPU can run the module; prints why if not.
static int checkModule(const LazyModule *m) {
  int gpu, built;
  // What is built for an unknown capability is left to the driver.
  if (canRun(m, 0, &built))
    return 1;
  if (!queryCapability(&gpu))
    return 0;
  // The mock GPU runtime has no capability unless a test gives it one.
  if (!gpu || canRun(m, gpu, &built))
    return 1;
  fprintf(stderr,
          "dhir_gpu: the program's GPU kernels were built for sm_%d, but this "
          "GPU is an sm_%d, which cannot run them: compile the program with "
          "\"arch\": \"sm_%d\" for the GPUs in the cluster config%s\n",
          built, gpu, gpu,
          gpu > built ? ", or embed the kernels as PTX (gpu-binary-format=isa),"
                        " which also runs on later GPUs"
                      : "");
  return 0;
}

// Makes MLIR's CUDA wrappers use `device`. They use one GPU per process: the
// one that is the calling thread's default when they are first called. So this
// calls them. 0 if they do not use it then, after printing why.
static int bindWrappers(void) {
  mgpuSetDefaultDevice(device);
  void *stream = __real_mgpuStreamCreate();
  if (!stream) {
    fprintf(stderr, "dhir_gpu: cannot create a CUDA stream on GPU %d\n",
            device);
    return 0;
  }
  __real_mgpuStreamDestroy(stream);
  int handle, active = 0;
  unsigned flags;
  if (!cuDeviceGet(&handle, device) &&
      !cuDevicePrimaryCtxGetState(handle, &flags, &active) && active)
    return 1;
  fprintf(stderr,
          "dhir_gpu: cannot use GPU %d: the program used another one before "
          "its first DHIR function\n",
          device);
  return 0;
}

// Called by buildRankNodeMaps on the ranks of GPU nodes, before any task runs.
// From then on, this process uses the GPU `chosen` of those it sees. 0 if it
// cannot, or that cannot run the program's kernels, after printing why.
int dhir_gpu_use_device(int chosen) {
  int ok = 1;
  pthread_mutex_lock(&modulesLock);
  int change = chosen != device;
  device = chosen;
  hasDevice = 1;
  for (LazyModule *m = modules; m && ok; m = m->next)
    ok = checkModule(m);
  // The first GPU is every thread's default to begin with.
  if (ok && change)
    ok = bindWrappers();
  pthread_mutex_unlock(&modulesLock);
  return ok;
}

// Whether this process runs a node with GPUs.
int dhir_gpu_has_device(void) { return hasDevice; }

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
  pthread_mutex_lock(&modulesLock);
  m->next = modules;
  modules = m;
  pthread_mutex_unlock(&modulesLock);
  return m;
}

void *__wrap_mgpuModuleLoad(void *data, size_t gpuBlobSize) {
  return record(data, gpuBlobSize, 0, 0);
}

void *__wrap_mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize) {
  return record(data, assemblySize, optLevel, 1);
}

static void *load(const LazyModule *m) {
  return m->jit ? __real_mgpuModuleLoadJIT(m->data, m->optLevel, m->size)
                : __real_mgpuModuleLoad(m->data, m->size);
}

// Loads the module the first time. That needs GPU memory, so if it fails, it is
// tried again without the data that is only kept there (the thread that runs
// the schedule looks up the tasks' kernels, so it may free that). If that does
// not help, the program ends: a rank whose tasks need the GPU cannot go on, and
// the CUDA wrappers only print the error. The module has no name of its own, so
// the message gives the kernel asked for. The lock is still held then, so no
// other thread tries again.
void *__wrap_mgpuModuleGetFunction(void *handle, const char *name) {
  LazyModule *m = handle;
  pthread_mutex_lock(&m->lock);
  if (!m->module) {
    // It may have been recorded after the check at the start.
    if (!checkModule(m))
      abort();
    m->module = load(m);
    if (!m->module && dhir_gpu_free_unused && dhir_gpu_free_unused())
      m->module = load(m);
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
  pthread_mutex_lock(&modulesLock);
  LazyModule **link = &modules;
  while (*link != m)
    link = &(*link)->next;
  *link = m->next;
  pthread_mutex_unlock(&modulesLock);
  if (dhir_gpu_drop_constants)
    dhir_gpu_drop_constants();
  if (m->module)
    __real_mgpuModuleUnload(m->module);
  pthread_mutex_destroy(&m->lock);
  free(m);
}

// For the profiler: this program's GPU calls are reported.
int dhir_gpu_linked(void) { return 1; }
