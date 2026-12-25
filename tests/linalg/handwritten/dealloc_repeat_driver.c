#include "driver_utils.h"
#include <malloc.h>
#include <sys/resource.h>
enum { N = 64, NN = N * N, WARMUP = 20, CALLS = 400 };
void mm_relu_add(MR2_T, MR2_T, MR2_T);

// AddressSanitizer's count of the heap bytes in use, when the program is linked
// with it (NULL otherwise).
size_t __sanitizer_get_current_allocated_bytes(void) __attribute__((weak));

// The memory in use, in KiB: the peak resident set size (ru_maxrss is in KiB on
// Linux). AddressSanitizer keeps freed memory for a while instead of reusing
// it, so the resident set grows without a leak: there, its own count.
static long memory_kb(void) {
  if (__sanitizer_get_current_allocated_bytes)
    return (long)(__sanitizer_get_current_allocated_bytes() / 1024);
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    perror("getrusage");
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  return usage.ru_maxrss;
}

// Makes the MPI library touch its message buffers before the measurement. Over
// UCX (Ubuntu's MPICH), a rank writes the messages it sends into the receiver's
// queue, shared memory with 256 slots of 8 KiB per receiver, and its resident
// set grows by the pages of each slot it has not written before: by up to 5 MiB
// in all, over the first 1000 calls or so. The messages here have the sizes of
// the kernel's.
static void fill_mpi_buffers(void) {
  enum { ROUNDS = 1000, SIZE = 8192 };
  static char out[SIZE], in[SIZE];
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  for (int i = 0; i < ROUNDS; i++)
    for (int shift = 1; shift < size; shift++)
      for (int bytes = SIZE / 2; bytes <= SIZE; bytes += SIZE / 2)
        MPI_Sendrecv(out, bytes, MPI_BYTE, (rank + shift) % size, 0, in, bytes,
                     MPI_BYTE, (rank - shift + size) % size, 0, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
}

// The resident shared memory, in KiB (-1 if unknown).
static long shared_kb(void) {
  long kb = -1;
  char line[256];
  FILE *status = fopen("/proc/self/status", "r");
  if (!status)
    return kb;
  while (fgets(line, sizeof line, status))
    if (sscanf(line, "RssShmem: %ld", &kb) == 1)
      break;
  fclose(status);
  return kb;
}

// What memory_kb does not tell apart: a leak (the heap in use grows with the
// calls), fragmentation (only the heap's size does) and the MPI library's
// shared memory.
typedef struct {
  struct mallinfo2 heap;
  long shared;
} MemoryKinds;

static MemoryKinds memory_kinds(void) {
  MemoryKinds kinds = {mallinfo2(), shared_kb()};
  return kinds;
}

static void print_kinds(int rank, int call, MemoryKinds kinds) {
  fprintf(stderr,
          "rank %d: after call %d: heap in use %zu B of %zu B, mapped blocks "
          "%zu B, shared memory %ld KiB\n",
          rank, call, kinds.heap.uordblks, kinds.heap.arena, kinds.heap.hblkhd,
          kinds.shared);
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  static float a[NN], b[NN], out[NN], want[NN];
  dh_pattern(a, NN, 7, 9);
  dh_pattern(b, NN, 5, 7);
  dh_matmul_ref(a, b, want, N, N, N);
  for (int i = 0; i < NN; i++)
    want[i] = (want[i] > 0.0f ? want[i] : 0.0f) + a[i];

  // Each call allocates three 16 KiB buffers on every rank (the two
  // intermediates and the result, which is copied into the out-param):
  // leaking them would add about 18 MiB over the measured calls.
  static const int points[] = {WARMUP, 100, 200, CALLS};
  enum { POINTS = sizeof points / sizeof points[0] };
  long used[POINTS];
  MemoryKinds first = {0}, last = {0};
  fill_mpi_buffers();
  for (int call = 1, point = 0; call <= CALLS; call++) {
    mm_relu_add(MR2(a, N, N), MR2(b, N, N), MR2(out, N, N));
    if (call != points[point])
      continue;
    used[point++] = memory_kb();
    if (call == WARMUP)
      first = memory_kinds();
    if (call == CALLS)
      last = memory_kinds();
  }
  long growth_kb = used[POINTS - 1] - used[0];

  int bad = rank == 0 ? dh_compare(out, want, NN, 0.0f, 0.0f) : 0;
  // Memory growth does not depend on what the kernel computed: it is checked
  // under the mock GPU runtime too.
  int leaked = growth_kb > 2048;
  if (leaked) {
    fprintf(stderr, "rank %d: memory grew by %ld KiB over %d calls\n", rank,
            growth_kb, CALLS - WARMUP);
    for (int i = 0; i < POINTS; i++)
      fprintf(stderr, "rank %d: after call %d: memory %ld KiB\n", rank,
              points[i], used[i]);
    print_kinds(rank, WARMUP, first);
    print_kinds(rank, CALLS, last);
  }
  return dh_finish_host(rank, bad, leaked);
}
