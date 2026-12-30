// See dhirGpuMemory.h. Links with the --wrap flags listed in dhirGpu.c.
//
// Everything the runtime does on the GPU goes through one stream, in order: a
// kernel sees the copies made before it, and freed device memory can be reused
// at once, since what still uses it comes first. The host waits only before it
// uses what the device has written, before it changes memory that a copy to the
// device may still be reading (see DHIR_GPU_PAGEABLE), and before device memory
// is really freed.
#include "dhirGpuMemory.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void *mgpuMemAlloc(uint64_t sizeBytes, void *stream, bool isHostShared);
void mgpuMemFree(void *ptr, void *stream);
void mgpuMemcpy(void *dst, void *src, size_t sizeBytes, void *stream);
void *__real_mgpuStreamCreate(void);
void __real_mgpuStreamDestroy(void *stream);

// The CUDA driver's. MLIR's wrappers of these print an error and go on, and the
// program would end with wrong results.
typedef unsigned long long DevicePtr;
int cuMemcpyAsync(DevicePtr dst, DevicePtr src, size_t bytes, void *stream);
int cuMemsetD32Async(DevicePtr dst, unsigned value, size_t count, void *stream);
int cuStreamSynchronize(void *stream);

// The PMPI profiler (libdhir_profile), when linked: it fills its GPU columns
// from these.
void dhir_prof_gpu_memcpy(double ms) __attribute__((weak));
void dhir_prof_gpu_sync(double ms) __attribute__((weak));

#pragma weak dhir_mock_gpu_host_stale
#pragma weak dhir_mock_gpu_check_current
#pragma weak dhir_mock_gpu_task_writes

static void *growArray(void *array, size_t count, size_t *capacity,
                       size_t elementSize) {
  if (count < *capacity)
    return array;
  *capacity = *capacity ? 2 * *capacity : 16;
  array = realloc(array, *capacity * elementSize);
  if (!array) {
    fputs("dhir_gpu: out of host memory\n", stderr);
    abort();
  }
  return array;
}

//===----------------------------------------------------------------------===//
// Sets of bytes
//===----------------------------------------------------------------------===//

typedef struct {
  size_t begin, end;
} Range;

// Ranges in ascending order that neither overlap nor touch.
typedef struct {
  Range *ranges;
  size_t count, capacity;
} RangeSet;

static void insertRange(RangeSet *set, size_t at, Range range) {
  set->ranges =
      growArray(set->ranges, set->count, &set->capacity, sizeof(Range));
  memmove(set->ranges + at + 1, set->ranges + at,
          (set->count - at) * sizeof(Range));
  set->ranges[at] = range;
  set->count++;
}

static void removeRanges(RangeSet *set, size_t first, size_t count) {
  if (count == 0)
    return;
  memmove(set->ranges + first, set->ranges + first + count,
          (set->count - first - count) * sizeof(Range));
  set->count -= count;
}

static void addRange(RangeSet *set, Range range) {
  size_t first = 0;
  while (first < set->count && set->ranges[first].end < range.begin)
    first++;
  size_t last = first;
  for (; last < set->count && set->ranges[last].begin <= range.end; last++) {
    if (set->ranges[last].begin < range.begin)
      range.begin = set->ranges[last].begin;
    if (set->ranges[last].end > range.end)
      range.end = set->ranges[last].end;
  }
  removeRanges(set, first, last - first);
  insertRange(set, first, range);
}

static void subtractRange(RangeSet *set, Range range) {
  for (size_t i = 0; i < set->count && set->ranges[i].begin < range.end;) {
    Range old = set->ranges[i];
    if (old.end <= range.begin) {
      i++;
      continue;
    }
    removeRanges(set, i, 1);
    if (old.begin < range.begin)
      insertRange(set, i++, (Range){old.begin, range.begin});
    if (old.end > range.end)
      insertRange(set, i++, (Range){range.end, old.end});
  }
}

// The first part of `range`, from *from on, that is in `set` (`inside`) or that
// is not; false if there is none. Moves *from behind it.
static bool nextPart(const RangeSet *set, Range range, bool inside,
                     size_t *from, Range *part) {
  size_t at = *from;
  for (size_t i = 0; i < set->count && at < range.end; i++) {
    Range r = set->ranges[i];
    if (r.end <= at)
      continue;
    if (inside) {
      if (r.begin >= range.end)
        break;
      part->begin = r.begin > at ? r.begin : at;
      part->end = r.end < range.end ? r.end : range.end;
      *from = part->end;
      return true;
    }
    if (r.begin > at) {
      part->begin = at;
      part->end = r.begin < range.end ? r.begin : range.end;
      *from = part->end;
      return true;
    }
    at = r.end;
  }
  if (inside || at >= range.end)
    return false;
  *part = (Range){at, range.end};
  *from = range.end;
  return true;
}

//===----------------------------------------------------------------------===//
// State
//===----------------------------------------------------------------------===//

// Device memory; `bytes` is what was allocated, which may be more than is used.
typedef struct {
  char *device;
  size_t bytes;
} Block;

// A host buffer and its device copy.
typedef struct {
  char *host;
  size_t bytes;
  Block block;
  // Bytes of the buffer whose device copy is current, and those of them whose
  // host copy is not.
  RangeSet current, newer;
  uint64_t lastTask; // The last task that used it
} Buffer;

// What the current task uses, and where it is on the device.
typedef struct {
  char *base;
  size_t baseBytes;
  char *host;
  size_t bytes;
  int32_t access;
  char *device;
  Block local; // Non-cached allocation, possibly carried from the last launch.
  int32_t previous;
  bool retain, discharge;
} Operand;

// What the current task writes of a Buffer.
typedef struct {
  Buffer *buffer;
  Range range;
} Write;

typedef struct {
  Buffer **items; // By ascending host address
  size_t count, capacity;
} BufferList;

static enum { UNSET, KEEP_NONE, KEEP_WEIGHTS, KEEP_ALL } residency;
// The host ranges of `buffers` do not overlap. Those of `constants` may: they
// are found by their address and size.
static BufferList buffers, constants;
static struct {
  Block *items;
  size_t count, capacity;
} pool; // Free device memory
static struct {
  Operand *items;
  size_t count, capacity;
} operands;
// Retained slots indexed by the preceding launch's operands. A nonempty
// slot with a null device was managed by the cache, which can evict it
// after copying back any newer bytes. A zero-size slot was not retained.
static struct {
  Block *items;
  size_t count, capacity;
} carried;
static struct {
  Write *items;
  size_t count, capacity;
} writes;

static void *stream;
static bool streamBusy; // Work was added since the host last waited...
static bool copyingIn;  // ...and it includes copies from the host
static bool inTask;     // Between the first dhir_gpu_task_uses and task_done
static bool placed;     // The operands have their device memory
static uint64_t task;   // Numbers the tasks; a Buffer with this one is in use

static void freeEverything(void);

static void init(void) {
  if (residency != UNSET)
    return;
  const char *value = getenv("DHIR_GPU_RESIDENCY");
  if (!value || !*value || !strcmp(value, "none")) {
    residency = KEEP_NONE;
  } else if (!strcmp(value, "weights")) {
    residency = KEEP_WEIGHTS;
  } else if (!strcmp(value, "all")) {
    residency = KEEP_ALL;
  } else {
    fprintf(stderr,
            "dhir_gpu: DHIR_GPU_RESIDENCY is '%s', but must be none, weights "
            "or all\n",
            value);
    exit(1);
  }
}

//===----------------------------------------------------------------------===//
// The stream
//===----------------------------------------------------------------------===//

static double nowMs(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// Ends the program if `call` failed. The driver reports an error of a kernel or
// a copy by a later call, at the latest when the host waits for the device.
static void check(int error, const char *call) {
  if (!error)
    return;
  fprintf(stderr,
          "dhir_gpu: %s failed with CUDA error %d, which an earlier kernel or "
          "copy may have caused\n",
          call, error);
  abort();
}

static void synchronize(void *s) {
  check(cuStreamSynchronize(s), "cuStreamSynchronize");
}

static void copy(void *dst, void *src, size_t bytes, void *s) {
  if (bytes)
    check(cuMemcpyAsync((uintptr_t)dst, (uintptr_t)src, bytes, s),
          "cuMemcpyAsync");
}

static void *getStream(void) {
  if (!stream && !(stream = __real_mgpuStreamCreate())) {
    fputs("dhir_gpu: cannot create a CUDA stream\n", stderr);
    abort();
  }
  return stream;
}

// The kernels of a task run on the runtime's stream, and nothing in the task
// needs to wait for them. GPU code outside tasks keeps its own streams.
void *__wrap_mgpuStreamCreate(void) {
  return inTask ? getStream() : __real_mgpuStreamCreate();
}

void __wrap_mgpuStreamDestroy(void *s) {
  if (s != stream)
    __real_mgpuStreamDestroy(s);
}

static void synchronizeTimed(void *s) {
  if (!dhir_prof_gpu_sync) {
    synchronize(s);
    return;
  }
  double start = nowMs();
  synchronize(s);
  dhir_prof_gpu_sync(nowMs() - start);
}

void __wrap_mgpuStreamSynchronize(void *s) {
  if (s && s == stream)
    streamBusy = true; // A kernel was launched; see waitForDevice
  else
    synchronizeTimed(s);
}

static void waitForDevice(void) {
  if (streamBusy)
    synchronizeTimed(stream);
  streamBusy = copyingIn = false;
}

// When profiling, the copy waits for the work before it, which counts as
// synchronization, and is then timed until it is done. So the time of the
// kernels is in the GPU sync column and that of the copies in the other.
void __wrap_mgpuMemcpy(void *dst, void *src, size_t sizeBytes, void *s) {
  if (!dhir_prof_gpu_memcpy) {
    copy(dst, src, sizeBytes, s);
    return;
  }
  if (s && s == stream)
    waitForDevice();
  double start = nowMs();
  copy(dst, src, sizeBytes, s);
  synchronize(s);
  dhir_prof_gpu_memcpy(nowMs() - start);
}

static void copyOnStream(void *dst, void *src, size_t bytes) {
  mgpuMemcpy(dst, src, bytes, getStream());
  streamBusy = true;
}

static void copyIn(char *device, char *host, size_t bytes) {
  copyOnStream(device, host, bytes);
  copyingIn = true;
}

//===----------------------------------------------------------------------===//
// Device memory
//===----------------------------------------------------------------------===//

static void freeBlock(Block block) {
  waitForDevice();
  mgpuMemFree(block.device, getStream());
}

static void releaseBlock(Block block) {
  if (residency == KEEP_NONE) {
    freeBlock(block);
    return;
  }
  pool.items = growArray(pool.items, pool.count, &pool.capacity, sizeof(Block));
  pool.items[pool.count++] = block;
}

static void emptyPool(void) {
  for (size_t i = 0; i < pool.count; i++)
    freeBlock(pool.items[i]);
  pool.count = 0;
}

static void markHostStale(Buffer *b, Range range, int stale) {
  if (dhir_mock_gpu_host_stale)
    dhir_mock_gpu_host_stale(b->host + range.begin,
                             (int64_t)(range.end - range.begin), stale);
}

// Gives the host what is newer on the device of `range`. The caller waits for
// the device.
static void copyBack(Buffer *b, Range range) {
  Range part;
  for (size_t at = range.begin; nextPart(&b->newer, range, true, &at, &part);) {
    markHostStale(b, part, 0);
    copyOnStream(b->host + part.begin, b->block.device + part.begin,
                 part.end - part.begin);
  }
  subtractRange(&b->newer, range);
}

// Removes a buffer from its list. What is newer on the device is lost.
static void dropBuffer(BufferList *list, size_t index) {
  Buffer *b = list->items[index];
  for (size_t i = 0; i < b->newer.count; i++)
    markHostStale(b, b->newer.ranges[i], 0);
  releaseBlock(b->block);
  free(b->current.ranges);
  free(b->newer.ranges);
  free(b);
  list->count--;
  memmove(list->items + index, list->items + index + 1,
          (list->count - index) * sizeof(Buffer *));
}

// Frees the device memory of the buffer of `list` that was used least recently,
// and not by the current task; false if there is none.
static bool evictFrom(BufferList *list) {
  size_t oldest = list->count;
  for (size_t i = 0; i < list->count; i++)
    if (list->items[i]->lastTask != task &&
        (oldest == list->count ||
         list->items[i]->lastTask < list->items[oldest]->lastTask))
      oldest = i;
  if (oldest == list->count)
    return false;
  copyBack(list->items[oldest], (Range){0, list->items[oldest]->bytes});
  waitForDevice();
  dropBuffer(list, oldest);
  emptyPool();
  return true;
}

// Device memory of at least `bytes` bytes; a null pointer if there is none even
// after freeing what the current task does not use. MLIR's CUDA wrappers print
// CUDA's error each time an allocation fails.
// A carried local block must match its tile exactly. The next task cannot
// evict this block even on retry, so excess capacity could make it fail
// within a budget sufficient for all of its operands.
static Block allocateBlock(size_t bytes, bool exact) {
  size_t best = pool.count;
  for (size_t i = 0; i < pool.count; i++)
    if (pool.items[i].bytes >= bytes && pool.items[i].bytes / 2 <= bytes &&
        (!exact || pool.items[i].bytes == bytes) &&
        (best == pool.count || pool.items[i].bytes < pool.items[best].bytes))
      best = i;
  if (best != pool.count) {
    Block block = pool.items[best];
    pool.items[best] = pool.items[--pool.count];
    return block;
  }

  // After the first allocation, so that this runs before CUDA shuts down.
  static bool registered;
  void *device = mgpuMemAlloc(bytes, getStream(), false);
  if (!registered)
    atexit(freeEverything);
  registered = true;
  if (device)
    return (Block){device, bytes};

  static bool reported;
  if (!reported && (pool.count || constants.count || buffers.count))
    fprintf(stderr,
            "dhir_gpu: cannot allocate %zu bytes of GPU memory: freeing data "
            "kept on the GPU, which will be copied again when it is needed\n",
            bytes);
  reported |= pool.count || constants.count || buffers.count;
  bool freed = pool.count > 0;
  emptyPool();
  while (true) {
    if (freed && (device = mgpuMemAlloc(bytes, getStream(), false)))
      return (Block){device, bytes};
    freed = evictFrom(&constants) || evictFrom(&buffers);
    if (!freed)
      return (Block){NULL, 0};
  }
}

//===----------------------------------------------------------------------===//
// Buffers
//===----------------------------------------------------------------------===//

// The index of the first buffer of `buffers` that ends after `host`.
static size_t firstBufferAfter(const char *host) {
  size_t lo = 0, hi = buffers.count;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (buffers.items[mid]->host + buffers.items[mid]->bytes <= host)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

// The part of [host, host + bytes) that lies in `b`, counted from its start;
// empty if they do not overlap.
static Range partIn(const Buffer *b, const char *host, size_t bytes) {
  uintptr_t start = (uintptr_t)b->host, end = start + b->bytes;
  uintptr_t from = (uintptr_t)host, to = from + bytes;
  if (from < start)
    from = start;
  if (to > end)
    to = end;
  return from < to ? (Range){from - start, to - start} : (Range){0, 0};
}

static Buffer *insertBuffer(BufferList *list, size_t at, char *host,
                            size_t bytes, Block block) {
  Buffer *b = calloc(1, sizeof *b);
  if (!b) {
    fputs("dhir_gpu: out of host memory\n", stderr);
    abort();
  }
  b->host = host;
  b->bytes = bytes;
  b->block = block;
  list->items =
      growArray(list->items, list->count, &list->capacity, sizeof(Buffer *));
  memmove(list->items + at + 1, list->items + at,
          (list->count - at) * sizeof(Buffer *));
  list->items[at] = b;
  list->count++;
  return b;
}

// The buffer that holds [host, host + bytes): a new one for the whole of
// [base, base + baseBytes) if there is none. Null if it cannot have one: there
// is no device memory for it, or it overlaps other buffers the current task
// uses.
static Buffer *getBuffer(char *base, size_t baseBytes, char *host,
                         size_t bytes) {
  if (host < base || host + bytes > base + baseBytes) {
    base = host;
    baseBytes = bytes;
  }
  size_t first = firstBufferAfter(base);
  for (size_t i = first; i < buffers.count; i++) {
    Range part = partIn(buffers.items[i], host, bytes);
    if (part.end - part.begin == bytes)
      return buffers.items[i];
  }
  size_t end = first;
  for (; end < buffers.count && buffers.items[end]->host < base + baseBytes;
       end++)
    if (buffers.items[end]->lastTask == task)
      return NULL;
  for (size_t i = first; i < end; i++)
    copyBack(buffers.items[i], (Range){0, buffers.items[i]->bytes});
  if (end > first)
    waitForDevice();
  while (end > first)
    dropBuffer(&buffers, --end);

  Block block = allocateBlock(baseBytes, false);
  if (!block.device)
    return NULL;
  // Allocating may have dropped buffers before this one.
  return insertBuffer(&buffers, firstBufferAfter(base), base, baseBytes, block);
}

static void copyInMissing(Buffer *b, Range range) {
  Range part;
  if (dhir_mock_gpu_check_current)
    for (size_t at = range.begin;
         nextPart(&b->current, range, true, &at, &part);) {
      Range same;
      for (size_t from = part.begin;
           nextPart(&b->newer, part, false, &from, &same);)
        dhir_mock_gpu_check_current(b->block.device + same.begin,
                                    b->host + same.begin,
                                    (int64_t)(same.end - same.begin));
    }
  for (size_t at = range.begin;
       nextPart(&b->current, range, false, &at, &part);)
    copyIn(b->block.device + part.begin, b->host + part.begin,
           part.end - part.begin);
  addRange(&b->current, range);
}

// The device copy of a constant; null if there is no device memory for it.
static char *acquireConstant(char *host, size_t bytes) {
  size_t lo = 0, hi = constants.count;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    Buffer *b = constants.items[mid];
    if (b->host < host || (b->host == host && b->bytes < bytes))
      lo = mid + 1;
    else
      hi = mid;
  }
  Buffer *b = lo < constants.count ? constants.items[lo] : NULL;
  if (!b || b->host != host || b->bytes != bytes) {
    size_t before = constants.count;
    Block block = allocateBlock(bytes, false);
    if (!block.device)
      return NULL;
    // Allocating may have dropped others: look for the place again.
    if (constants.count != before)
      for (lo = 0; lo < constants.count; lo++)
        if (constants.items[lo]->host > host ||
            (constants.items[lo]->host == host &&
             constants.items[lo]->bytes > bytes))
          break;
    b = insertBuffer(&constants, lo, host, bytes, block);
  }
  b->lastTask = task;
  copyInMissing(b, (Range){0, bytes});
  return b->block.device;
}

//===----------------------------------------------------------------------===//
// Tasks
//===----------------------------------------------------------------------===//

// A failed placement may retry with smaller allocations. A carried tile
// belongs to the previous launch until placement succeeds on either path.
static Block inherited(const Operand *o) {
  if (o->previous < 0 || !o->bytes)
    return (Block){0};
  // A discharged local result may never have reached host memory.
  if ((size_t)o->previous >= carried.count ||
      carried.items[o->previous].bytes != o->bytes) {
    fprintf(stderr,
            "dhir_gpu: previous operand %d has no retained %zu-byte tile\n",
            o->previous, o->bytes);
    abort();
  }
  return carried.items[o->previous];
}

// Gives an operand of the current task device memory, current if the task reads
// it: with `keep`, the device copy of its whole buffer.
static bool placeOperand(Operand *o, bool keep) {
  o->local = inherited(o);
  if (o->local.device) {
    o->device = o->local.device;
    return true;
  }
  o->device = NULL;
  if (o->bytes == 0)
    return true;
  if ((o->access & DHIR_GPU_CONSTANT) && residency >= KEEP_WEIGHTS) {
    o->device = acquireConstant(o->host, o->bytes);
  } else if (keep && !(o->access & DHIR_GPU_TEMPORARY) &&
             residency == KEEP_ALL) {
    Buffer *b = getBuffer(o->base, o->baseBytes, o->host, o->bytes);
    if (b) {
      b->lastTask = task;
      Range range = partIn(b, o->host, o->bytes);
      if (o->access & DHIR_GPU_READ)
        copyInMissing(b, range);
      // The task may take the same bytes as an input too, after this: they are
      // the task's result only once it is done.
      if (o->access & DHIR_GPU_WRITE) {
        writes.items = growArray(writes.items, writes.count, &writes.capacity,
                                 sizeof(Write));
        writes.items[writes.count++] = (Write){b, range};
      }
      o->device = b->block.device + range.begin;
    }
  }
  if (!o->device) {
    if (o->access & DHIR_GPU_READ)
      dhir_gpu_host_access(o->host, (int64_t)o->bytes, DHIR_GPU_READ);
    o->local = allocateBlock(o->bytes, o->retain);
    o->device = o->local.device;
    if (o->device && (o->access & DHIR_GPU_READ))
      copyIn(o->device, o->host, o->bytes);
  }
  return o->device;
}

static bool placeOperands(bool keep) {
  for (size_t i = 0; i < operands.count; i++)
    if (!placeOperand(&operands.items[i], keep))
      return false;
  return true;
}

// Frees all device memory, also what the current task has got so far: none of
// its kernels was launched yet.
static void freeForTask(void) {
  writes.count = 0;
  for (size_t i = 0; i < buffers.count; i++)
    copyBack(buffers.items[i], (Range){0, buffers.items[i]->bytes});
  waitForDevice();
  while (buffers.count)
    dropBuffer(&buffers, buffers.count - 1);
  while (constants.count)
    dropBuffer(&constants, constants.count - 1);
  for (size_t i = 0; i < operands.count; i++) {
    Operand *o = &operands.items[i];
    if (o->local.device && !inherited(o).device)
      freeBlock(o->local);
    o->local = (Block){0};
  }
  emptyPool();
}

// Whole buffers can take the memory that the task's other operands need. Then
// the task gets just the bytes it uses.
static void placeTask(void) {
  placed = true;
  if (!placeOperands(true)) {
    freeForTask();
    if (!placeOperands(false)) {
      size_t bytes = 0;
      for (size_t i = 0; i < operands.count; i++)
        bytes += operands.items[i].bytes;
      fprintf(stderr,
              "dhir_gpu: cannot allocate the %zu bytes of GPU memory that a "
              "GPU task needs\n%s",
              bytes,
              residency == KEEP_NONE
                  ? ""
                  : "dhir_gpu: if other processes share the GPU, "
                    "DHIR_GPU_RESIDENCY=none keeps none of its memory between "
                    "tasks\n");
      abort();
    }
  }
  if (dhir_mock_gpu_task_writes)
    for (size_t i = 0; i < operands.count; i++)
      if (operands.items[i].device &&
          (operands.items[i].access & DHIR_GPU_WRITE))
        dhir_mock_gpu_task_writes(operands.items[i].device,
                                  (int64_t)operands.items[i].bytes);
}

//===----------------------------------------------------------------------===//
// Entry points
//===----------------------------------------------------------------------===//

void dhir_gpu_task_uses(void *base, int64_t baseBytes, void *host,
                        int64_t bytes, int32_t access) {
  assert(!placed && "a task names all it uses before it acquires any");
  int32_t how = access & (DHIR_GPU_READ | DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
  assert((how == DHIR_GPU_READ || how == (DHIR_GPU_READ | DHIR_GPU_WRITE) ||
          how == (DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE)) &&
         "a task that does not overwrite all it writes has to read it");
  assert((!(access & DHIR_GPU_CONSTANT) || how == DHIR_GPU_READ) &&
         "a task writes a constant");
  assert(!(access & DHIR_GPU_PAGEABLE) && "a flag for the host's accesses");
  (void)how;
  init();
  if (!inTask) {
    inTask = true;
    task++;
  }
  operands.items = growArray(operands.items, operands.count, &operands.capacity,
                             sizeof(Operand));
  operands.items[operands.count++] =
      (Operand){base,   baseBytes > 0 ? (size_t)baseBytes : 0,
                host,   bytes > 0 ? (size_t)bytes : 0,
                access, NULL,
                {0},    -1,
                false,  false};
}

void dhir_gpu_task_link(int32_t previous, int32_t retain, int32_t discharge) {
  assert(inTask && !placed && operands.count);
  Operand *o = &operands.items[operands.count - 1];
  assert(!discharge || (retain && (o->access & DHIR_GPU_WRITE)));
  o->previous = previous;
  o->retain = retain;
  o->discharge = discharge;
}

void *dhir_gpu_acquire(int32_t index) {
  assert(index >= 0 && (size_t)index < operands.count &&
         "the task did not name this operand");
  if (!placed)
    placeTask();
  return operands.items[index].device;
}

void dhir_gpu_task_done(void) {
  inTask = placed = false;
  for (size_t i = 0; i < writes.count; i++) {
    Write w = writes.items[i];
    addRange(&w.buffer->current, w.range);
    addRange(&w.buffer->newer, w.range);
    markHostStale(w.buffer, w.range, 1);
  }
  writes.count = 0;

  // Record the logical size even for cached tiles. Only local allocations
  // transfer ownership of a device pointer to the next launch.
  carried.count = 0;
  bool wait = false;
  for (size_t i = 0; i < operands.count; i++) {
    Operand *o = &operands.items[i];
    if (o->retain && o->device) {
      while (carried.count <= i) {
        carried.items = growArray(carried.items, carried.count,
                                  &carried.capacity, sizeof(Block));
        carried.items[carried.count++] = (Block){0};
      }
      carried.items[i] = o->local.device ? o->local : (Block){NULL, o->bytes};
    }
    if (!o->local.device)
      continue;
    if ((o->access & DHIR_GPU_WRITE) && !o->discharge) {
      dhir_gpu_host_access(o->host, (int64_t)o->bytes,
                           DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
      copyOnStream(o->host, o->device, o->bytes);
      wait = true;
    }
    // A temporary host packing buffer can be released after this call.
    wait |= !o->retain && (o->access & DHIR_GPU_READ);
  }
  if (wait)
    waitForDevice();
  for (size_t i = 0; i < operands.count; i++)
    if (operands.items[i].local.device && !operands.items[i].retain)
      releaseBlock(operands.items[i].local);
  operands.count = 0;
  if (dhir_mock_gpu_task_writes)
    dhir_mock_gpu_task_writes(NULL, 0);
}

void dhir_gpu_host_access(void *host, int64_t bytes, int32_t access) {
  assert((!inTask || access == DHIR_GPU_READ) &&
         "the host writes memory in the middle of a GPU task");
  assert((!(access & DHIR_GPU_OVERWRITE) ||
          (access & (DHIR_GPU_READ | DHIR_GPU_WRITE)) == DHIR_GPU_WRITE) &&
         "what the host overwrites is not copied back for it to read");
  assert(!(access & (DHIR_GPU_CONSTANT | DHIR_GPU_TEMPORARY)) &&
         "flags for what a task uses");
  if (bytes <= 0)
    return;
  bool wait = false;
  for (size_t i = firstBufferAfter(host); i < buffers.count; i++) {
    Buffer *b = buffers.items[i];
    Range range = partIn(b, host, (size_t)bytes);
    if (range.begin == range.end)
      break;
    if (!(access & DHIR_GPU_OVERWRITE)) {
      size_t at = range.begin;
      Range part;
      wait |= nextPart(&b->newer, range, true, &at, &part);
      copyBack(b, range);
    }
    if (!(access & DHIR_GPU_WRITE))
      continue;
    // A copy to the device may still be reading pinned memory.
    size_t from = range.begin;
    Range part;
    wait |= copyingIn && !(access & DHIR_GPU_PAGEABLE) &&
            nextPart(&b->current, range, true, &from, &part);
    for (size_t at = range.begin; nextPart(&b->newer, range, true, &at, &part);)
      markHostStale(b, part, 0);
    subtractRange(&b->newer, range);
    subtractRange(&b->current, range);
  }
  if (wait)
    waitForDevice();
}

void dhir_gpu_before_exchange(void *host, int64_t bytes, int32_t owner,
                              int32_t me, int32_t toAllNodes) {
  assert(!inTask && "between a GPU task's first and last call");
  // Only node 0 or every node gets the region; node 0 keeps its own.
  if (owner == me) {
    if (toAllNodes || me != 0)
      dhir_gpu_host_access(host, bytes, DHIR_GPU_READ);
  } else if (toAllNodes || me == 0) {
    dhir_gpu_host_access(host, bytes, DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
  }
}

void dhir_gpu_copy(void *dstBase, int64_t dstBaseBytes, void *dst, void *src,
                   int64_t bytes) {
  assert(!inTask && "between a GPU task's first and last call");
  if (bytes <= 0 || dst == src)
    return;
  size_t size = (size_t)bytes;
  size_t index = firstBufferAfter(src);
  Buffer *from = index < buffers.count ? buffers.items[index] : NULL;
  Range range = from ? partIn(from, src, size) : (Range){0, 0};
  size_t at = range.begin;
  Range part;
  if (range.end - range.begin == size &&
      nextPart(&from->newer, range, true, &at, &part)) {
    task++;
    from->lastTask = task;
    Buffer *to = getBuffer(dstBase, (size_t)dstBaseBytes, dst, size);
    if (to && to != from) {
      to->lastTask = task;
      dhir_gpu_host_access(dst, bytes, DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
      size_t shift = partIn(to, dst, size).begin;
      for (at = range.begin; nextPart(&from->newer, range, true, &at, &part);) {
        size_t offset = part.begin - range.begin, n = part.end - part.begin;
        copyOnStream(to->block.device + shift + offset,
                     from->block.device + part.begin, n);
        Range copied = {shift + offset, shift + offset + n};
        addRange(&to->current, copied);
        addRange(&to->newer, copied);
        markHostStale(to, copied, 1);
      }
      for (at = range.begin; nextPart(&from->newer, range, false, &at, &part);)
        memcpy((char *)dst + (part.begin - range.begin),
               (char *)src + (part.begin - range.begin), part.end - part.begin);
      return;
    }
  }
  dhir_gpu_host_access(src, bytes, DHIR_GPU_READ);
  dhir_gpu_host_access(dst, bytes, DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE);
  memmove(dst, src, size);
}

int32_t dhir_gpu_fill(void *base, int64_t baseBytes, void *host, int64_t bytes,
                      int32_t value) {
  assert(!inTask && "between a GPU task's first and last call");
  assert(bytes % 4 == 0 && "a fill of 32-bit elements");
  init();
  if (bytes <= 0 || residency != KEEP_ALL || !dhir_gpu_has_device())
    return 0;
  task++;
  Buffer *b = getBuffer(base, (size_t)baseBytes, host, (size_t)bytes);
  if (!b)
    return 0;
  b->lastTask = task;
  // The host's memory does not change, so no copy from it has to end first.
  dhir_gpu_host_access(host, bytes,
                       DHIR_GPU_WRITE | DHIR_GPU_OVERWRITE | DHIR_GPU_PAGEABLE);
  Range range = partIn(b, host, (size_t)bytes);
  check(cuMemsetD32Async((uintptr_t)(b->block.device + range.begin),
                         (unsigned)value, (size_t)bytes / 4, getStream()),
        "cuMemsetD32Async");
  streamBusy = true;
  addRange(&b->current, range);
  addRange(&b->newer, range);
  markHostStale(b, range, 1);
  return 1;
}

int32_t dhir_gpu_copies_on_device(void *host, int64_t bytes) {
  size_t i = firstBufferAfter(host);
  if (bytes <= 0 || i == buffers.count)
    return 0;
  Buffer *b = buffers.items[i];
  Range range = partIn(b, host, (size_t)bytes), part;
  size_t newer = range.begin, missing = range.begin;
  return range.end - range.begin == (size_t)bytes &&
         nextPart(&b->newer, range, true, &newer, &part) &&
         !nextPart(&b->current, range, false, &missing, &part);
}

void dhir_gpu_discard(void *host, int64_t bytes) {
  assert(!inTask && "between a GPU task's first and last call");
  if (bytes <= 0)
    return;
  size_t i = firstBufferAfter(host);
  while (i < buffers.count) {
    Buffer *b = buffers.items[i];
    Range range = partIn(b, host, (size_t)bytes);
    if (range.begin == range.end)
      break;
    if (range.end - range.begin != b->bytes) {
      copyBack(b, (Range){0, b->bytes});
      waitForDevice();
    }
    dropBuffer(&buffers, i);
  }
}

void dhir_gpu_sync_host(void) {
  assert(!inTask && "between a GPU task's first and last call");
  for (size_t i = 0; i < buffers.count; i++)
    copyBack(buffers.items[i], (Range){0, buffers.items[i]->bytes});
  waitForDevice();
  while (buffers.count)
    dropBuffer(&buffers, buffers.count - 1);
}

int32_t dhir_gpu_free_unused(void) {
  bool freed = pool.count > 0;
  emptyPool();
  while (evictFrom(&constants) || evictFrom(&buffers))
    freed = true;
  return freed;
}

void dhir_gpu_drop_constants(void) {
  while (constants.count)
    dropBuffer(&constants, constants.count - 1);
}

static void freeEverything(void) {
  while (buffers.count)
    dropBuffer(&buffers, buffers.count - 1);
  dhir_gpu_drop_constants();
  for (size_t i = 0; i < carried.count; i++)
    if (carried.items[i].device)
      freeBlock(carried.items[i]);
  carried.count = 0;
  emptyPool();
  if (stream)
    __real_mgpuStreamDestroy(stream);
  stream = NULL;
}
