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
//   (tests/tools/driver_utils.h) skip their result check. A launch zeroes every
//   live device buffer, so what a kernel would have computed reads as zeros,
//   not as the uninitialized host memory copied in before it: host code may use
//   it as an index (the index tables of an interpolation, on a cluster where
//   CPU nodes run part of the program).
//
// Module, allocation, copy, free and launch calls are logged, one line each, to
// $DHIR_MOCK_GPU_LOG.<rank> (rank from the MPI launcher's environment, else the
// pid), or stderr without the variable; stream calls are only counted. At exit,
// a summary line counts the calls and leak lines list the device buffers never
// freed (modules are unloaded later, by global destructors). Device buffers are
// named d1, d2, ... in allocation order so that logs do not depend on
// addresses.
#define _GNU_SOURCE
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
} counts;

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

static void init(void);

static void logLine(const char *fmt, ...) {
  init();
  va_list ap;
  va_start(ap, fmt);
  vfprintf(logFile, fmt, ap);
  fputc('\n', logFile);
  va_end(ap);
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
          "modules_loaded=%ld",
          counts.allocs, counts.frees, live, liveBytes, counts.h2d, counts.d2h,
          counts.d2d, counts.h2h, counts.launches, counts.syncs,
          counts.streamsCreated, counts.streamsDestroyed, counts.modulesLoaded);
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

void *mgpuModuleLoad(void *data, size_t gpuBlobSize) {
  (void)data;
  counts.modulesLoaded++;
  logLine("module_load bytes=%zu", gpuBlobSize);
  static int module;
  return &module;
}

// For PTX (gpu-binary-format=isa), which CUDA compiles at load time.
void *mgpuModuleLoadJIT(void *data, int optLevel, size_t assemblySize) {
  (void)data;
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
  // Anonymous private pages read as zeros after MADV_DONTNEED, which needs no
  // access to them.
  for (size_t i = 0; i < numBuffers; i++)
    if (madvise(buffers[i].base, buffers[i].mapped, MADV_DONTNEED) != 0)
      fail("cannot zero d%d", buffers[i].id);
}

void *mgpuStreamCreate(void) {
  counts.streamsCreated++;
  streams++;
  return &streams;
}

void mgpuStreamDestroy(void *stream) {
  (void)stream;
  counts.streamsDestroyed++;
}

void mgpuStreamSynchronize(void *stream) {
  (void)stream;
  counts.syncs++;
}

void *mgpuMemAlloc(uint64_t sizeBytes, void *stream, bool isHostShared) {
  (void)stream;
  init();
  if (isHostShared)
    fail("host-shared allocation of %llu bytes is not mocked",
         (unsigned long long)sizeBytes);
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

void mgpuMemcpy(void *dst, void *src, size_t sizeBytes, void *stream) {
  (void)stream;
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
    logLine("memcpy h2d d%d+%td bytes=%zu", d->id, (char *)dst - d->base,
            sizeBytes);
  } else if (s) {
    counts.d2h++;
    logLine("memcpy d2h d%d+%td bytes=%zu", s->id, (char *)src - s->base,
            sizeBytes);
  } else {
    counts.h2h++;
    logLine("memcpy h2h bytes=%zu", sizeBytes);
  }
}
