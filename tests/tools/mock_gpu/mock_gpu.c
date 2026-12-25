// A mock of MLIR's CUDA runtime wrappers (mlir/lib/ExecutionEngine/
// CudaRuntimeWrappers.cpp), for host-side tests of GPU programs on machines
// without a GPU. It defines the mgpu* functions that DHIR's lowered code calls
// (read from the generated LLVM IR) and checks how the host uses device memory:
//
// - Device memory is mmap'ed PROT_NONE, so a host load or store of it faults; a
//   SIGSEGV handler names the device buffer and exits with status 3.
// - mgpuMemcpy makes the device side accessible, copies and protects it again.
//   A copy that is not inside one device buffer, or a free of a pointer that is
//   not a live device buffer, is an error (status 3).
// - Kernel launches are recorded, not run: results are not computed, so tests
//   must check the log, never the values. dhir_mock_gpu_active() lets drivers
//   (tests/tools/driver_utils.h) skip their result check. A launch zeroes what
//   the task writes, as libdhir_gpu says (every live device buffer without it),
//   so what a kernel would have computed reads as zeros, not as the
//   uninitialized host memory copied in before it: host code may use it as an
//   index (the index tables of an interpolation, on a cluster where CPU nodes
//   run part of the program).
// - libdhir_gpu (libs/dhirGpuMemory.h) keeps data on the device. A task that
//   reads a device copy that should equal the host's, but does not, is an error
//   (status 3): the host wrote the buffer without telling libdhir_gpu. So is a
//   host write to a buffer whose newer contents are on the device, noticed when
//   these are copied back, dropped or written again. In a program built with
//   AddressSanitizer, a host read of such a buffer is an error too, and either
//   access is reported where it happens (use-after-poison).
// - With DHIR_MOCK_GPU_MEMORY, the device has that many bytes; an allocation
//   that does not fit returns null, as MLIR's wrappers do.
// - With DHIR_MOCK_GPU_CAPABILITY=<major>.<minor>, the CUDA driver functions
//   that libdhir_gpu asks for the GPU's compute capability answer that;
//   without it 0.0, with which libdhir_gpu checks nothing.
// - The host has as many GPUs as DHIR_FAKE_GPU_COUNT says, or one. As in MLIR's
//   wrappers, the process uses the one that mgpuSetDefaultDevice named before
//   the first other call, for good; choosing another one later, or one that
//   there is not, is an error (status 3). On another GPU than the first, each
//   line of the log ends in " device=<number>". Using one with
//   CUDA_VISIBLE_DEVICES set and empty, as for a rank on a CPU node, is an
//   error too.
// - libdhir_gpu calls the CUDA driver itself where MLIR's wrappers would ignore
//   an error (cuMemcpyAsync, cuMemsetD32Async, cuStreamSynchronize): these
//   never fail here.
//
// Module, allocation, copy, fill, free and launch calls are logged, a line
// each, to $DHIR_MOCK_GPU_LOG.<rank> (rank from the MPI launcher's environment,
// else the pid), or stderr without the variable; stream calls are only counted.
// At exit, a summary line counts the calls and leak lines list the device
// buffers never freed (modules are unloaded later, by global destructors).
// Device buffers are named d1, d2, ... in allocation order so that logs do not
// depend on addresses.
#define _GNU_SOURCE
#include "../../../libs/dhirGpuMemory.h"

#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

typedef struct {
  char *base;
  size_t bytes, mapped;
  int id;
} Buffer;

typedef struct {
  char name[256];
} Function;

// The live device buffers, in no particular order: a free swaps the last one
// into the freed slot, so lookups stay proportional to what is live, not to
// every buffer a long run ever allocated.
static Buffer *buffers;
static size_t numBuffers, capBuffers;
static FILE *logFile;
static long pageSize;
static int streams;
static struct {
  long allocs, frees, h2d, d2h, d2d, h2h, launches, syncs, streamsCreated,
      streamsDestroyed, modulesLoaded;
  // h2dBytes and d2hBytes: copied; liveBytes and peakBytes: allocated.
  long long h2dBytes, d2hBytes, liveBytes, peakBytes;
} counts;

// What the current task writes on the device, once libdhir_gpu has said so for
// some task.
static bool knowsWrites;
static struct {
  char *device;
  size_t bytes;
} *taskWrites;
static size_t numWrites, capWrites;

// The host memory whose newer contents are on the device, as it was when they
// became newer. The ranges do not overlap.
typedef struct {
  char *host, *copy;
  size_t bytes;
} StaleRange;
static StaleRange *stale;
static size_t numStale, capStale;

// AddressSanitizer's, if the program is built with it.
void __asan_poison_memory_region(void const volatile *, size_t)
    __attribute__((weak));
void __asan_unpoison_memory_region(void const volatile *, size_t)
    __attribute__((weak));

static void fail(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fputs("mock GPU: error: ", stderr);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  va_end(ap);
  if (logFile && logFile != stderr) {
    va_start(ap, fmt);
    fputs("error: ", logFile);
    vfprintf(logFile, fmt, ap);
    fputc('\n', logFile);
    va_end(ap);
    fflush(logFile);
  }
  _exit(3);
}

// The GPU that the process uses; -1 until the first call that needs one.
static int usedDevice = -1;
static _Thread_local int defaultDevice;

static void init(void);

static void logLine(const char *fmt, ...) {
  init();
  va_list ap;
  va_start(ap, fmt);
  vfprintf(logFile, fmt, ap);
  if (usedDevice > 0)
    fprintf(logFile, " device=%d", usedDevice);
  fputc('\n', logFile);
  va_end(ap);
}

static void checkDevice(int device) {
  const char *text = getenv("DHIR_FAKE_GPU_COUNT");
  int count = text && *text ? atoi(text) : 1;
  if (device < 0 || device >= count)
    fail("there is no GPU %d: the host has %d", device, count);
}

// Called first by what the wrappers do in their one context, which belongs to
// the first caller's default device.
static void useDevice(void) {
  const char *visible = getenv("CUDA_VISIBLE_DEVICES");
  if (visible && !*visible)
    fail("a rank without a GPU uses one");
  if (usedDevice < 0)
    usedDevice = defaultDevice;
}

void mgpuSetDefaultDevice(int32_t device) {
  checkDevice(device);
  if (usedDevice >= 0 && usedDevice != device)
    fail("GPU %d is chosen after GPU %d was used", device, usedDevice);
  defaultDevice = device;
}

// The live buffer that holds `p`, if any.
static Buffer *findBuffer(const void *p) {
  for (size_t i = 0; i < numBuffers; i++) {
    Buffer *b = &buffers[i];
    if ((const char *)p >= b->base && (const char *)p < b->base + b->mapped)
      return b;
  }
  return NULL;
}

static void onSegv(int sig, siginfo_t *info, void *ctx) {
  (void)sig;
  (void)ctx;
  // Not async-signal-safe, but the process is about to exit.
  Buffer *b = findBuffer(info->si_addr);
  if (b)
    fail("the host accessed device memory: d%d+%td (a %zu-byte device buffer)",
         b->id, (char *)info->si_addr - b->base, b->bytes);
  signal(SIGSEGV, SIG_DFL);
  raise(SIGSEGV);
}

static void summary(void) {
  long live = 0, liveBytes = 0;
  for (size_t i = 0; i < numBuffers; i++) {
    logLine("leak d%d bytes=%zu", buffers[i].id, buffers[i].bytes);
    live++;
    liveBytes += (long)buffers[i].bytes;
  }
  logLine("summary allocs=%ld frees=%ld live=%ld live_bytes=%ld h2d=%ld "
          "d2h=%ld d2d=%ld h2h=%ld launches=%ld syncs=%ld streams=%ld/%ld "
          "modules_loaded=%ld h2d_bytes=%lld d2h_bytes=%lld peak_bytes=%lld",
          counts.allocs, counts.frees, live, liveBytes, counts.h2d, counts.d2h,
          counts.d2d, counts.h2h, counts.launches, counts.syncs,
          counts.streamsCreated, counts.streamsDestroyed, counts.modulesLoaded,
          counts.h2dBytes, counts.d2hBytes, counts.peakBytes);
  fflush(logFile);
}

// Runs before the first call, which may come from another constructor (the
// one that loads the program's GPU module).
static void init(void) {
  if (logFile)
    return;
  pageSize = sysconf(_SC_PAGESIZE);
  const char *prefix = getenv("DHIR_MOCK_GPU_LOG");
  logFile = stderr;
  if (prefix && *prefix) {
    const char *rank = getenv("OMPI_COMM_WORLD_RANK");
    if (!rank)
      rank = getenv("PMI_RANK");
    char path[4096];
    if (rank)
      snprintf(path, sizeof path, "%s.%s", prefix, rank);
    else
      snprintf(path, sizeof path, "%s.pid%d", prefix, (int)getpid());
    logFile = fopen(path, "w");
    if (!logFile)
      fail("cannot write %s", path);
  }
  setvbuf(logFile, NULL, _IOLBF, 0);
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = onSegv;
  sa.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &sa, NULL);
  atexit(summary);
}

__attribute__((constructor)) static void initAtLoad(void) { init(); }

// For drivers: true when this mock is linked (they declare it weak).
int dhir_mock_gpu_active(void) { return 1; }

// The CUDA driver's.
int cuInit(unsigned flags) {
  (void)flags;
  return 0;
}

int cuDeviceGet(int *device, int ordinal) {
  checkDevice(ordinal);
  *device = ordinal;
  return 0;
}

int cuDeviceGetAttribute(int *value, int attribute, int device) {
  (void)device;
  const char *text = getenv("DHIR_MOCK_GPU_CAPABILITY");
  int major = 0, minor = 0, end = 0;
  if (text && *text &&
      (sscanf(text, "%d.%d%n", &major, &minor, &end) != 2 || text[end]))
    fail("DHIR_MOCK_GPU_CAPABILITY is '%s', but must be like 6.1", text);
  // The driver API's numbers for the major and the minor version.
  if (attribute != 75 && attribute != 76)
    fail("device attribute %d is not mocked", attribute);
  *value = attribute == 75 ? major : minor;
  return 0;
}

int cuDevicePrimaryCtxGetState(int device, unsigned *flags, int *active) {
  *flags = 0;
  *active = device == usedDevice;
  return 0;
}

void *mgpuModuleLoad(void *data, size_t gpuBlobSize) {
  (void)data;
  useDevice();
  counts.modulesLoaded++;
  logLine("module_load bytes=%zu", gpuBlobSize);
  static int module;
  return &module;
}

// For PTX (gpu-binary-format=isa), which CUDA compiles at load time.
void *mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize) {
  (void)data;
  useDevice();
  counts.modulesLoaded++;
  logLine("module_load_jit bytes=%zu O=%d", assemblySize, optLevel);
  static int module;
  return &module;
}

void mgpuModuleUnload(void *module) {
  (void)module;
  logLine("module_unload");
}

void *mgpuModuleGetFunction(void *module, const char *name) {
  (void)module;
  Function *f = calloc(1, sizeof *f);
  snprintf(f->name, sizeof f->name, "%s", name);
  logLine("get_function %s", name);
  return f;
}

void mgpuLaunchKernel(void *function, intptr_t gridX, intptr_t gridY,
                      intptr_t gridZ, intptr_t blockX, intptr_t blockY,
                      intptr_t blockZ, int32_t smem, void *stream,
                      void **params, void **extra, size_t paramsCount) {
  (void)stream;
  (void)params;
  (void)extra;
  counts.launches++;
  logLine("launch %s grid=%ld,%ld,%ld block=%ld,%ld,%ld smem=%d params=%zu",
          ((Function *)function)->name, (long)gridX, (long)gridY, (long)gridZ,
          (long)blockX, (long)blockY, (long)blockZ, smem, paramsCount);
  // CUDA's limits for compute capability 3.0 and later.
  if (gridX < 1 || gridY < 1 || gridZ < 1 || blockX < 1 || blockY < 1 ||
      blockZ < 1)
    fail("launch of %s with an empty grid or block",
         ((Function *)function)->name);
  if (gridX > 2147483647L || gridY > 65535 || gridZ > 65535)
    fail("launch of %s: grid %ld,%ld,%ld exceeds 2^31-1,65535,65535",
         ((Function *)function)->name, (long)gridX, (long)gridY, (long)gridZ);
  if (blockX > 1024 || blockY > 1024 || blockZ > 64 ||
      blockX * blockY * blockZ > 1024)
    fail("launch of %s: block %ld,%ld,%ld exceeds 1024 threads",
         ((Function *)function)->name, (long)blockX, (long)blockY,
         (long)blockZ);
  if (knowsWrites) {
    for (size_t i = 0; i < numWrites; i++) {
      Buffer *b = findBuffer(taskWrites[i].device);
      if (!b)
        fail("the task writes freed device memory");
      mprotect(b->base, b->mapped, PROT_READ | PROT_WRITE);
      memset(taskWrites[i].device, 0, taskWrites[i].bytes);
      mprotect(b->base, b->mapped, PROT_NONE);
    }
    return;
  }
  // Anonymous private pages read as zeros after MADV_DONTNEED, which needs no
  // access to them.
  for (size_t i = 0; i < numBuffers; i++)
    if (madvise(buffers[i].base, buffers[i].mapped, MADV_DONTNEED) != 0)
      fail("cannot zero d%d", buffers[i].id);
}

void *mgpuStreamCreate(void) {
  useDevice();
  counts.streamsCreated++;
  streams++;
  return &streams;
}

void mgpuStreamDestroy(void *stream) {
  (void)stream;
  counts.streamsDestroyed++;
}

int cuStreamSynchronize(void *stream) {
  (void)stream;
  counts.syncs++;
  return 0;
}

void *mgpuMemAlloc(uint64_t sizeBytes, void *stream, bool isHostShared) {
  (void)stream;
  init();
  useDevice();
  if (isHostShared)
    fail("host-shared allocation of %llu bytes is not mocked",
         (unsigned long long)sizeBytes);
  static long long limit = -1;
  if (limit < 0) {
    const char *value = getenv("DHIR_MOCK_GPU_MEMORY");
    char *end = NULL;
    limit = value && *value ? strtoll(value, &end, 10) : 0;
    if (end && (*end || limit <= 0))
      fail("DHIR_MOCK_GPU_MEMORY is '%s', but must be a number of bytes",
           value);
  }
  if (limit && counts.liveBytes + (long long)sizeBytes > limit) {
    logLine("alloc failed bytes=%llu", (unsigned long long)sizeBytes);
    return NULL;
  }
  size_t mapped =
      ((sizeBytes ? sizeBytes : 1) + pageSize - 1) / pageSize * pageSize;
  void *p = mmap(NULL, mapped, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    fail("cannot map %zu bytes", mapped);
  if (numBuffers == capBuffers) {
    capBuffers = capBuffers ? 2 * capBuffers : 64;
    buffers = realloc(buffers, capBuffers * sizeof *buffers);
  }
  Buffer *b = &buffers[numBuffers++];
  counts.allocs++;
  counts.liveBytes += (long long)sizeBytes;
  if (counts.liveBytes > counts.peakBytes)
    counts.peakBytes = counts.liveBytes;
  *b = (Buffer){p, sizeBytes, mapped, (int)counts.allocs};
  logLine("alloc d%d bytes=%llu", b->id, (unsigned long long)sizeBytes);
  return p;
}

void mgpuMemFree(void *ptr, void *stream) {
  (void)stream;
  Buffer *b = findBuffer(ptr);
  if (!b || b->base != ptr)
    fail("free of %p, which is not a live device buffer", ptr);
  munmap(b->base, b->mapped);
  counts.liveBytes -= (long long)b->bytes;
  counts.frees++;
  logLine("free d%d", b->id);
  *b = buffers[--numBuffers];
}

// The device buffer [p, p + bytes) lies in, or NULL if p is host memory; an
// error if it straddles a buffer's end.
static Buffer *deviceSide(const void *p, size_t bytes, const char *what) {
  Buffer *b = findBuffer(p);
  if (b && (const char *)p + bytes > b->base + b->bytes)
    fail("memcpy %s d%d+%td, %zu bytes, overruns the %zu-byte buffer", what,
         b->id, (const char *)p - b->base, bytes, b->bytes);
  return b;
}

static void copyMemory(void *dst, void *src, size_t sizeBytes) {
  Buffer *d = deviceSide(dst, sizeBytes, "to");
  Buffer *s = deviceSide(src, sizeBytes, "from");
  if (d)
    mprotect(d->base, d->mapped, PROT_READ | PROT_WRITE);
  if (s)
    mprotect(s->base, s->mapped, PROT_READ | PROT_WRITE);
  // A device-to-device copy may overlap, as cudaMemcpy allows within a buffer.
  memmove(dst, src, sizeBytes);
  if (d)
    mprotect(d->base, d->mapped, PROT_NONE);
  if (s)
    mprotect(s->base, s->mapped, PROT_NONE);
  if (d && s) {
    counts.d2d++;
    logLine("memcpy d2d d%d+%td <- d%d+%td bytes=%zu", d->id,
            (char *)dst - d->base, s->id, (char *)src - s->base, sizeBytes);
  } else if (d) {
    counts.h2d++;
    counts.h2dBytes += (long long)sizeBytes;
    logLine("memcpy h2d d%d+%td bytes=%zu", d->id, (char *)dst - d->base,
            sizeBytes);
  } else if (s) {
    counts.d2h++;
    counts.d2hBytes += (long long)sizeBytes;
    logLine("memcpy d2h d%d+%td bytes=%zu", s->id, (char *)src - s->base,
            sizeBytes);
  } else {
    counts.h2h++;
    logLine("memcpy h2h bytes=%zu", sizeBytes);
  }
}

// For programs without libdhir_gpu, which replaces it.
void mgpuMemcpy(void *dst, void *src, size_t sizeBytes, void *stream) {
  (void)stream;
  copyMemory(dst, src, sizeBytes);
}

int cuMemcpyAsync(unsigned long long dst, unsigned long long src, size_t bytes,
                  void *stream) {
  (void)stream;
  copyMemory((void *)(uintptr_t)dst, (void *)(uintptr_t)src, bytes);
  return 0;
}

int cuMemsetD32Async(unsigned long long device, unsigned value, size_t count,
                     void *stream) {
  (void)stream;
  void *dst = (void *)(uintptr_t)device;
  Buffer *d = deviceSide(dst, 4 * count, "to");
  if (!d)
    fail("memset of %p, which is not device memory", dst);
  mprotect(d->base, d->mapped, PROT_READ | PROT_WRITE);
  for (size_t i = 0; i < count; i++)
    ((unsigned *)dst)[i] = value;
  mprotect(d->base, d->mapped, PROT_NONE);
  logLine("memset d%d+%td bytes=%zu value=%#x", d->id, (char *)dst - d->base,
          4 * count, value);
  return 0;
}

void dhir_mock_gpu_task_writes(void *device, int64_t bytes) {
  knowsWrites = true;
  if (!device) {
    numWrites = 0;
    return;
  }
  if (numWrites == capWrites) {
    capWrites = capWrites ? 2 * capWrites : 16;
    taskWrites = realloc(taskWrites, capWrites * sizeof *taskWrites);
  }
  taskWrites[numWrites].device = device;
  taskWrites[numWrites++].bytes = (size_t)bytes;
}

void dhir_mock_gpu_check_current(void *device, void *host, int64_t bytes) {
  Buffer *b = deviceSide(device, (size_t)bytes, "from");
  if (!b)
    fail("%p is not device memory", device);
  mprotect(b->base, b->mapped, PROT_READ);
  int64_t at = 0;
  while (at < bytes && ((char *)device)[at] == ((char *)host)[at])
    at++;
  mprotect(b->base, b->mapped, PROT_NONE);
  if (at < bytes)
    fail("a task reads stale device memory: the host changed the buffer copied "
         "to d%d, at byte %td, without telling libdhir_gpu",
         b->id, (char *)device - b->base + at);
}

static void addStale(char *host, const char *contents, size_t bytes) {
  if (numStale == capStale) {
    capStale = capStale ? 2 * capStale : 64;
    stale = realloc(stale, capStale * sizeof *stale);
  }
  StaleRange *r = &stale[numStale++];
  *r = (StaleRange){host, malloc(bytes), bytes};
  memcpy(r->copy, contents, bytes);
}

// The host's [host, host + bytes) is stale no longer. Nothing may have changed
// it while it was.
static void removeStale(char *host, size_t bytes) {
  for (size_t i = 0; i < numStale;) {
    StaleRange r = stale[i];
    char *begin = r.host > host ? r.host : host;
    char *end =
        r.host + r.bytes < host + bytes ? r.host + r.bytes : host + bytes;
    if (begin >= end) {
      i++;
      continue;
    }
    for (char *p = begin; p < end; p++)
      if (*p != r.copy[p - r.host])
        fail("the host changed byte %td of a %zu-byte region whose newer "
             "contents are on the device, without telling libdhir_gpu",
             p - r.host, r.bytes);
    stale[i] = stale[--numStale];
    if (r.host < begin)
      addStale(r.host, r.copy, (size_t)(begin - r.host));
    if (end < r.host + r.bytes)
      addStale(end, r.copy + (end - r.host), (size_t)(r.host + r.bytes - end));
    free(r.copy);
  }
}

void dhir_mock_gpu_host_stale(void *host, int64_t bytes, int isStale) {
  if (__asan_unpoison_memory_region)
    __asan_unpoison_memory_region(host, (size_t)bytes);
  removeStale(host, (size_t)bytes);
  if (!isStale)
    return;
  addStale(host, host, (size_t)bytes);
  if (__asan_poison_memory_region)
    __asan_poison_memory_region(host, (size_t)bytes);
}
