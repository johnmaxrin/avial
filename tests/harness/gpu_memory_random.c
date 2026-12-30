// Random calls of libdhir_gpu's device memory functions (libs/dhirGpuMemory.h)
// on a small device that does what the tasks ask for, checked against the same
// steps on plain host memory. The device's stream is as lazy as CUDA allows:
// kernels and copies are done when the host waits for the stream, except that
// memory that is not pinned is read when its copy is issued. So the host sees a
// wrong value if a copy is missing, and also if the runtime does not wait for
// one.
//
// Arguments: number of steps, seed, bytes of device memory (0: no limit), the
// most bytes a region has (default: a whole buffer), and the function of the
// CUDA driver that returns an error, if any. Or --handoff for the bounded
// two-launch cases below, --bad-link or --bad-size for a malformed handoff.
#include "../../libs/dhirGpuMemory.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int step;
static unsigned long seed;

static void fail(const char *what) {
  printf("error: %s (step %d, seed %lu)\n", what, step, seed);
  exit(1);
}

//===----------------------------------------------------------------------===//
// The host's buffers, and what they should hold
//===----------------------------------------------------------------------===//

enum { BUFFERS = 7, CONSTANTS = 3, SIZE = 48, PINNED = 3 };

// The first PINNED buffers are the caller's, who pinned them. The rows of
// `memory` lie next to each other, like buffers malloc returns.
static unsigned char memory[BUFFERS + CONSTANTS][SIZE];
static unsigned char expected[BUFFERS + CONSTANTS][SIZE];

static bool isPinned(const void *p) {
  return (const unsigned char *)p >= memory[0] &&
         (const unsigned char *)p < memory[PINNED];
}

//===----------------------------------------------------------------------===//
// The device
//===----------------------------------------------------------------------===//

typedef struct {
  unsigned char *memory;
  int32_t bytes, access;
} Operand;

enum { MAX_OPERANDS = 4 };

// A copy, a kernel if `operands` is not 0, or without `src`, a fill with the
// 32-bit `salt`.
typedef struct {
  unsigned char *dst, *src, *staged;
  size_t bytes;
  Operand operand[MAX_OPERANDS];
  int operands, salt;
} Work;

static Work queue[4096];
static int queued;
static size_t deviceBytes, deviceLimit;
static int streams;
static long copies, copiesOnDevice, fills;
static int maxRegion;

// Reads all inputs, then writes: all of an output that is overwritten, and
// every third byte of another one.
static void runKernel(const Operand *operand, int operands, int salt) {
  unsigned sum = (unsigned)salt;
  for (int i = 0; i < operands; i++)
    if (operand[i].access & DHIR_GPU_READ)
      for (int k = 0; k < operand[i].bytes; k++)
        sum = sum * 31 + operand[i].memory[k];
  for (int i = 0; i < operands; i++)
    if (operand[i].access & DHIR_GPU_WRITE)
      for (int k = 0; k < operand[i].bytes; k++)
        if ((operand[i].access & DHIR_GPU_OVERWRITE) || k % 3 == 0)
          operand[i].memory[k] = (unsigned char)(sum + (unsigned)(k * 7 + i));
}

static void fill(unsigned char *memory, size_t bytes, int value) {
  for (size_t k = 0; k + sizeof value <= bytes; k += sizeof value)
    memcpy(memory + k, &value, sizeof value);
}

static Work *enqueue(void) {
  if (queued == sizeof queue / sizeof *queue)
    fail("the host never waits");
  memset(&queue[queued], 0, sizeof *queue);
  return &queue[queued++];
}

// The driver function that fails, if any.
static const char *failing;
static int result(const char *call) {
  return failing && !strcmp(failing, call) ? 719
                                           : 0; // CUDA_ERROR_LAUNCH_FAILED
}

int cuStreamSynchronize(void *stream) {
  (void)stream;
  for (int i = 0; i < queued; i++) {
    Work *w = &queue[i];
    if (w->operands)
      runKernel(w->operand, w->operands, w->salt);
    else if (!w->src)
      fill(w->dst, w->bytes, w->salt);
    else
      memcpy(w->dst, w->staged ? w->staged : w->src, w->bytes);
    free(w->staged);
  }
  queued = 0;
  return result("cuStreamSynchronize");
}

void *__real_mgpuStreamCreate(void) {
  streams++;
  return &streams;
}
void __real_mgpuStreamDestroy(void *stream) {
  (void)stream;
  streams--;
}

static struct {
  char *begin;
  size_t bytes;
} blocks[64];
enum { BLOCKS = sizeof blocks / sizeof *blocks };

static int findBlock(const void *p) {
  for (int i = 0; i < BLOCKS; i++)
    if (blocks[i].begin && (const char *)p >= blocks[i].begin &&
        (const char *)p < blocks[i].begin + blocks[i].bytes)
      return i;
  return -1;
}

void *mgpuMemAlloc(uint64_t bytes, void *stream, bool isHostShared) {
  (void)stream;
  (void)isHostShared;
  if (deviceLimit && deviceBytes + bytes > deviceLimit)
    return NULL;
  int i = 0;
  while (i < BLOCKS && blocks[i].begin)
    i++;
  if (i == BLOCKS)
    fail("too many blocks of device memory");
  blocks[i].begin = malloc(bytes);
  blocks[i].bytes = bytes;
  memset(blocks[i].begin, 0xEE, bytes);
  deviceBytes += bytes;
  return blocks[i].begin;
}
void mgpuMemFree(void *ptr, void *stream) {
  (void)stream;
  if (queued)
    fail("device memory is freed while the stream may still use it");
  int i = findBlock(ptr);
  if (i < 0 || blocks[i].begin != ptr)
    fail("what is freed is not device memory");
  deviceBytes -= blocks[i].bytes;
  free(ptr);
  blocks[i].begin = NULL;
}

int cuMemcpyAsync(unsigned long long to, unsigned long long from, size_t bytes,
                  void *stream) {
  void *dst = (void *)(uintptr_t)to, *src = (void *)(uintptr_t)from;
  (void)stream;
  copies++;
  copiesOnDevice += findBlock(dst) >= 0 && findBlock(src) >= 0;
  Work *w = enqueue();
  w->dst = dst;
  w->src = src;
  w->bytes = bytes;
  if (findBlock(src) < 0 && !isPinned(src)) {
    w->staged = malloc(bytes);
    memcpy(w->staged, src, bytes);
  }
  return result("cuMemcpyAsync");
}

int cuMemsetD32Async(unsigned long long to, unsigned value, size_t count,
                     void *stream) {
  void *dst = (void *)(uintptr_t)to;
  (void)stream;
  if (findBlock(dst) < 0)
    fail("what is filled is not device memory");
  fills++;
  Work *w = enqueue();
  w->dst = dst;
  w->bytes = 4 * count;
  w->salt = (int)value;
  return result("cuMemsetD32Async");
}

// In libdhir_gpu's other object file, which this program does not link.
int dhir_gpu_has_device(void) { return 1; }

void *__wrap_mgpuStreamCreate(void);
void __wrap_mgpuStreamDestroy(void *stream);
void __wrap_mgpuStreamSynchronize(void *stream);
void __wrap_mgpuMemcpy(void *dst, void *src, size_t bytes, void *stream);
void mgpuMemcpy(void *dst, void *src, size_t bytes, void *stream) {
  __wrap_mgpuMemcpy(dst, src, bytes, stream);
}

//===----------------------------------------------------------------------===//
// Random steps
//===----------------------------------------------------------------------===//

static unsigned long state;
static int pick(int n) {
  state = state * 6364136223846793005ul + 1442695040888963407ul;
  return (int)((state >> 33) % (unsigned long)n);
}

typedef struct {
  int buffer, begin, bytes;
} Region;

// All of a buffer, or half of the time a part of it.
static Region pickRegion(int firstBuffer, int buffersToPick) {
  Region r = {firstBuffer + pick(buffersToPick), 0, SIZE};
  if (pick(2)) {
    r.begin = pick(SIZE);
    r.bytes = 1 + pick(SIZE - r.begin);
  }
  if (r.bytes > maxRegion)
    r.bytes = maxRegion;
  return r;
}
static unsigned char *host(Region r) { return memory[r.buffer] + r.begin; }
static unsigned char *model(Region r) { return expected[r.buffer] + r.begin; }
static bool overlap(Region a, Region b) {
  return a.buffer == b.buffer && a.begin < b.begin + b.bytes &&
         b.begin < a.begin + a.bytes;
}

static void check(Region r, const char *what) {
  if (memcmp(host(r), model(r), (size_t)r.bytes))
    fail(what);
}

static void taskUses(Region r, int32_t access) {
  int kind = pick(8);
  if (kind == 0) {
    // A view of a buffer is sometimes all the program knows of it.
    dhir_gpu_task_uses(host(r), r.bytes, host(r), r.bytes, access);
  } else if (kind == 1) {
    // Or it knows a part of the buffer that does not even hold the view.
    int begin = pick(SIZE);
    dhir_gpu_task_uses(memory[r.buffer] + begin, 1 + pick(SIZE - begin),
                       host(r), r.bytes, access);
  } else {
    dhir_gpu_task_uses(memory[r.buffer], SIZE, host(r), r.bytes, access);
  }
}

static void launch(Operand *operand, int operands, int salt) {
  void *stream = __wrap_mgpuStreamCreate();
  Work *w = enqueue();
  memcpy(w->operand, operand, sizeof w->operand);
  w->operands = operands;
  w->salt = salt;
  __wrap_mgpuStreamSynchronize(stream);
  __wrap_mgpuStreamDestroy(stream);
}

// A pooled 48-byte block is usually a good fit for 32 bytes. Carrying the
// extra 16 bytes into the next task would prevent it from fitting in 64.
static void checkHandoff(void) {
  deviceLimit = 64;
  const int read = DHIR_GPU_READ | DHIR_GPU_TEMPORARY;
  const int write = DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE;
  dhir_gpu_task_uses(memory[0], SIZE, memory[0], SIZE, read);
  dhir_gpu_acquire(0);
  dhir_gpu_task_done(); // Return a 48-byte temporary to the pool.

  unsigned char packed[32] = {0}, reference[32];
  dhir_gpu_task_uses(packed, 32, packed, 32, write | DHIR_GPU_TEMPORARY);
  dhir_gpu_task_link(-1, 1, 1);
  Operand device[MAX_OPERANDS] = {{dhir_gpu_acquire(0), 32, write}};
  Operand plain[MAX_OPERANDS] = {{reference, 32, write}};
  launch(device, 1, 17);
  dhir_gpu_task_done();
  runKernel(plain, 1, 17);

  // In all mode, first try the output's whole 24-byte buffer. Retrying
  // with just its 16 written bytes must preserve the carried input.
  dhir_gpu_task_uses(memory[1], 24, memory[1], 16, write);
  dhir_gpu_task_uses(packed, 32, packed, 32, read);
  dhir_gpu_task_link(0, 0, 0);
  dhir_gpu_task_uses(memory[2], 16, memory[2], 16, read);
  plain[0] = (Operand){expected[1], 16, write};
  plain[1] = (Operand){reference, 32, read};
  plain[2] = (Operand){expected[2], 16, read};
  for (int i = 0; i < 3; i++)
    device[i] = (Operand){dhir_gpu_acquire(i), plain[i].bytes, plain[i].access};
  launch(device, 3, 19);
  dhir_gpu_task_done();
  runKernel(plain, 3, 19);
  dhir_gpu_sync_host();
  check((Region){1, 0, SIZE}, "wrong result after handoff");
  if (copies != 3 || packed[0] != 0)
    fail("carried tile went through host memory");
  puts("linked launches fit in 64 bytes");
}

// A dense tile and a constant can both be cached. In all mode the cache
// occupies all 64 bytes, so adding the output forces a retry with just the
// 16-byte input tile. Eviction must write the private result back first.
static void checkCachedLinks(void) {
  deviceLimit = 64;
  const int write = DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE;
  const int weight = DHIR_GPU_READ | DHIR_GPU_CONSTANT;
  for (int i = 0; i < 2; i++) {
    int access = i ? DHIR_GPU_READ : write;
    dhir_gpu_task_uses(memory[3], SIZE, memory[3], 16, access);
    dhir_gpu_task_link(i ? 0 : -1, !i, !i);
    dhir_gpu_task_uses(memory[BUFFERS], 16, memory[BUFFERS], 16, weight);
    dhir_gpu_task_link(i ? 1 : -1, !i, 0);
    dhir_gpu_task_uses(memory[4], SIZE, memory[4], 0, DHIR_GPU_READ);
    dhir_gpu_task_link(i ? 2 : -1, !i, 0);
    if (i)
      dhir_gpu_task_uses(memory[5], 16, memory[5], 16, write);
    if (dhir_gpu_acquire(2))
      fail("device memory for an empty linked tile");
    Operand plain[MAX_OPERANDS] = {{expected[3], 16, access},
                                   {expected[BUFFERS], 16, weight},
                                   {expected[5], 16, write}};
    Operand device[MAX_OPERANDS] = {{dhir_gpu_acquire(0), 16, access},
                                    {dhir_gpu_acquire(1), 16, weight}};
    if (i)
      device[2] = (Operand){dhir_gpu_acquire(3), 16, write};
    launch(device, 2 + i, 21 + i);
    dhir_gpu_task_done();
    runKernel(plain, 2 + i, 21 + i);
  }
  dhir_gpu_sync_host();
  check((Region){5, 0, 16}, "wrong result after cached handoff");
  puts("linked dense, constant and empty tiles");
}

static void runTask(void) {
  Operand device[MAX_OPERANDS] = {{0}}, plain[MAX_OPERANDS] = {{0}};
  Region region[MAX_OPERANDS];
  unsigned char temporary[MAX_OPERANDS][SIZE];
  int operands = 1 + pick(MAX_OPERANDS), salt = pick(1000);
  for (int i = 0; i < operands; i++) {
    int32_t access;
    int kind = pick(8);
    if (kind == 0) {
      region[i] = pickRegion(BUFFERS, CONSTANTS);
      access = DHIR_GPU_READ | DHIR_GPU_CONSTANT;
      taskUses(region[i], access);
    } else if (kind == 1) {
      // A packed copy of a part of a buffer.
      region[i] = pickRegion(0, BUFFERS);
      access = DHIR_GPU_READ | DHIR_GPU_TEMPORARY;
      dhir_gpu_host_access(host(region[i]), region[i].bytes, DHIR_GPU_READ);
      memcpy(temporary[i], host(region[i]), (size_t)region[i].bytes);
      dhir_gpu_task_uses(temporary[i], region[i].bytes, temporary[i],
                         region[i].bytes, access);
    } else {
      region[i] = pickRegion(0, BUFFERS);
      access = kind < 5   ? DHIR_GPU_READ
               : kind < 7 ? DHIR_GPU_READ | DHIR_GPU_WRITE
                          : DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE;
      // Tasks do not write the same memory through two operands.
      if (access & DHIR_GPU_WRITE)
        for (int k = 0; k < i; k++)
          if ((plain[k].access & DHIR_GPU_WRITE) &&
              overlap(region[i], region[k]))
            access = DHIR_GPU_READ;
      taskUses(region[i], access);
    }
    device[i] = (Operand){NULL, region[i].bytes, access};
    plain[i] = (Operand){model(region[i]), region[i].bytes, access};
  }
  dhir_gpu_task_uses(memory[0], SIZE, memory[0], 0, DHIR_GPU_READ);
  if (dhir_gpu_acquire(operands))
    fail("device memory for 0 bytes");
  for (int i = 0; i < operands; i++)
    device[i].memory = dhir_gpu_acquire(i);
  // Memory that is not pinned was read when its copy was issued.
  memset(temporary, 0xDD, sizeof temporary);
  if (pick(10) == 0) // More than one kernel
    launch(device, 0, 0), queued--;
  launch(device, operands, salt);
  dhir_gpu_task_done();
  runKernel(plain, operands, salt);
}

static void writeFromHost(Region r, int32_t access) {
  if (r.buffer >= PINNED)
    access |= DHIR_GPU_PAGEABLE;
  dhir_gpu_host_access(host(r), r.bytes, access);
  if (access & DHIR_GPU_READ)
    check(r, "the host reads old contents before it writes");
  for (int k = 0; k < r.bytes; k++)
    if ((access & DHIR_GPU_OVERWRITE) || pick(2))
      host(r)[k] = model(r)[k] = (unsigned char)pick(256);
}

static void copyRegion(void) {
  Region from = pickRegion(0, BUFFERS), to = from;
  to.buffer = pick(BUFFERS);
  to.begin = pick(SIZE - to.bytes + 1);
  if (overlap(from, to))
    return;
  if (pick(2)) {
    dhir_gpu_copy(memory[to.buffer], SIZE, host(to), host(from), from.bytes);
  } else if (dhir_gpu_copies_on_device(host(from), from.bytes)) {
    taskUses(from, DHIR_GPU_READ);
    taskUses(to, DHIR_GPU_READ | DHIR_GPU_WRITE);
    unsigned char *src = dhir_gpu_acquire(0), *dst = dhir_gpu_acquire(1);
    Work *w = enqueue();
    w->dst = dst;
    w->src = src;
    w->bytes = (size_t)from.bytes;
    __wrap_mgpuStreamSynchronize(__wrap_mgpuStreamCreate());
    dhir_gpu_task_done();
  } else {
    dhir_gpu_host_access(host(from), from.bytes, DHIR_GPU_READ);
    dhir_gpu_host_access(host(to), to.bytes, DHIR_GPU_WRITE);
    memcpy(host(to), host(from), (size_t)from.bytes);
  }
  memcpy(model(to), model(from), (size_t)from.bytes);
}

static void fillRegion(void) {
  Region r = pickRegion(0, BUFFERS);
  r.bytes -= r.bytes % 4;
  int value = pick(1 << 30);
  if (!dhir_gpu_fill(memory[r.buffer], SIZE, host(r), r.bytes, value)) {
    dhir_gpu_host_access(host(r), r.bytes, DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
    fill(host(r), (size_t)r.bytes, value);
  }
  fill(model(r), (size_t)r.bytes, value);
}

static void exchange(void) {
  Region r = pickRegion(0, BUFFERS);
  int me = pick(3), owner = pick(3), toAllNodes = pick(2);
  dhir_gpu_before_exchange(host(r), r.bytes, owner, me, toAllNodes);
  if (owner == me) {
    if (toAllNodes || me != 0)
      check(r, "a node sends old contents");
  } else if (toAllNodes || me == 0) {
    for (int k = 0; k < r.bytes; k++) // Receive
      host(r)[k] = model(r)[k] = (unsigned char)pick(256);
  }
}

// The host frees a buffer, or a part of what the program took for one, and
// another one with other contents takes its place.
static void replaceBuffer(void) {
  Region r = pickRegion(PINNED, BUFFERS - PINNED);
  dhir_gpu_discard(host(r), r.bytes);
  for (int k = 0; k < r.bytes; k++)
    host(r)[k] = model(r)[k] = (unsigned char)pick(256);
}

// The caller uses what it gets, and changes it without a word.
static void endCall(void) {
  dhir_gpu_sync_host();
  for (int i = 0; i < BUFFERS; i++) {
    check((Region){i, 0, SIZE}, "the caller reads old contents");
    for (int k = 0; k < SIZE; k++)
      memory[i][k] = expected[i][k] = (unsigned char)pick(256);
  }
}

static void atEnd(void) {
  printf("at exit: %zu bytes of device memory, %d streams, %d waiting\n",
         deviceBytes, streams, queued);
}

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "--handoff")) {
    atexit(atEnd);
    checkHandoff();
    checkCachedLinks();
    return 0;
  }
  if (argc == 2 &&
      (!strcmp(argv[1], "--bad-link") || !strcmp(argv[1], "--bad-size"))) {
    if (!strcmp(argv[1], "--bad-size")) {
      dhir_gpu_task_uses(memory[0], SIZE, memory[0], 16, DHIR_GPU_READ);
      dhir_gpu_task_link(-1, 1, 0);
      dhir_gpu_acquire(0);
      dhir_gpu_task_done();
    }
    dhir_gpu_task_uses(memory[0], SIZE, memory[0], SIZE, DHIR_GPU_READ);
    dhir_gpu_task_link(0, 0, 0);
    dhir_gpu_acquire(0);
    return 0;
  }
  if (argc < 4 || argc > 6)
    return 2;
  int steps = atoi(argv[1]);
  state = seed = (unsigned long)atol(argv[2]);
  deviceLimit = (size_t)atol(argv[3]);
  maxRegion = argc > 4 ? atoi(argv[4]) : SIZE;
  failing = argc > 5 ? argv[5] : NULL;
  atexit(atEnd); // Runs after the runtime's own, which is registered later.
  for (int i = 0; i < BUFFERS + CONSTANTS; i++)
    for (int k = 0; k < SIZE; k++)
      memory[i][k] = expected[i][k] = (unsigned char)pick(256);

  for (; step < steps; step++) {
    int kind = pick(42);
    if (kind < 20) {
      runTask();
    } else if (kind < 25) {
      Region r = pickRegion(0, BUFFERS);
      dhir_gpu_host_access(host(r), r.bytes, DHIR_GPU_READ);
      check(r, "the host reads old contents");
    } else if (kind < 27) {
      writeFromHost(pickRegion(0, BUFFERS), DHIR_GPU_WRITE);
    } else if (kind < 28) {
      writeFromHost(pickRegion(0, BUFFERS), DHIR_GPU_READ | DHIR_GPU_WRITE);
    } else if (kind < 30) {
      writeFromHost(pickRegion(0, BUFFERS),
                    DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
    } else if (kind < 34) {
      copyRegion();
    } else if (kind < 36) {
      exchange();
    } else if (kind < 38) {
      replaceBuffer();
    } else if (kind < 39) {
      endCall();
    } else if (kind < 40) {
      dhir_gpu_drop_constants();
    } else {
      fillRegion();
    }
  }
  endCall();
  printf("%d steps, copies: %s, on the device: %s, fills: %s\n", steps,
         copies ? "some" : "none", copiesOnDevice ? "some" : "none",
         fills ? "some" : "none");
  return 0;
}
