#include "driver_utils.h"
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
  long before = 0;
  for (int call = 0; call < CALLS; call++) {
    if (call == WARMUP)
      before = memory_kb();
    mm_relu_add(MR2(a, N, N), MR2(b, N, N), MR2(out, N, N));
  }
  long growth_kb = memory_kb() - before;

  int bad = rank == 0 ? dh_compare(out, want, NN, 0.0f, 0.0f) : 0;
  // Memory growth does not depend on what the kernel computed: it is checked
  // under the mock GPU runtime too.
  int leaked = growth_kb > 2048;
  if (leaked)
    fprintf(stderr, "rank %d: memory grew by %ld KiB over %d calls\n", rank,
            growth_kb, CALLS - WARMUP);
  return dh_finish_host(rank, bad, leaked);
}
