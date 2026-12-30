#include "driver_utils.h"

#define I32_MEMREF int32_t *, int32_t *, int64_t, int64_t, int64_t
typedef void Kernel(I32_MEMREF, I32_MEMREF);
extern Kernel adjacent, separated, shifted;
extern void serial_fission(I32_MEMREF, I32_MEMREF, I32_MEMREF);

static int run(int rank, Kernel *kernel, const char *name, int offset) {
  int32_t buf[16] = {0}, ref[16] = {0};
  if (kernel == shifted) {
    for (int i = 0; i < 8; ++i)
      ref[offset + i] = ref[i] + 1;
  } else {
    for (int i = 0; i < 8; ++i)
      ref[i] = 42;
    for (int i = 0; i < 6; ++i)
      ref[offset + (kernel == adjacent ? 2 : 0) + i] += 42;
  }
  kernel(MR1(buf, 8), MR1(buf + offset, 8));
  // The final disjoint result is gathered to root. The last owner must
  // have computed its tail and left another owner's head untouched.
  int size;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (kernel == shifted && offset == 8 && size > 1 && rank == size - 1 &&
      (buf[8] != 0 || buf[15] != 1)) {
    fprintf(stderr, "missing distributed disjoint work on rank %d\n", rank);
    return 1;
  }
  if (rank == 0) {
    for (int i = 0; i < 16; ++i) {
      if (buf[i] != ref[i]) {
        fprintf(stderr, "%s offset %d at %d got %d, expected %d\n", name,
                offset, i, buf[i], ref[i]);
        return 1;
      }
    }
  }
  return 0;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  // Exact and partial overlap, followed by a disjoint control.
  const int offsets[] = {0, 2, 8};
  for (int i = 0; i < 3; ++i) {
    int offset = offsets[i];
    bad |= run(rank, adjacent, "adjacent", offset);
    bad |= run(rank, separated, "separated", offset);
  }
  bad |= run(rank, shifted, "shifted", 1);
  bad |= run(rank, shifted, "shifted", 8);
  for (int alias = 0; alias <= 1; ++alias) {
    int32_t a = 0, b = 1, c[8] = {0};
    serial_fission(MR1(&a, 1), MR1(alias ? &a : &b, 1), MR1(c, 8));
    // With overlap, three repetitions of (a + 1) * 2 yield 14. Running
    // all increments before all multiplies would yield 24.
    if (a != (alias ? 14 : 3) || b != (alias ? 1 : 8)) {
      fprintf(stderr, "rank %d serial_fission alias=%d got %d,%d\n", rank,
              alias, a, b);
      bad = 1;
    }
    if (rank == 0)
      for (int i = 0; i < 8; ++i)
        bad |= c[i] != i;
  }
  // A disagreement is possible even with identical input values. Only the
  // last rank aliases. Every rank must run its complete, ordered copy.
  int n;
  MPI_Comm_size(MPI_COMM_WORLD, &n);
  if (n > 1) {
    int32_t buf[16] = {0};
    int overlap = rank == n - 1;
    int offset = overlap ? 1 : 8;
    shifted(MR1(buf, 8), MR1(buf + offset, 8));
    for (int i = 0; i < 8; ++i)
      if (buf[offset + i] != (overlap ? i + 1 : 1)) {
        fprintf(stderr, "rank %d did not run the ordered arm at %d\n", rank, i);
        bad = 1;
      }
  }
  return dh_finish(rank, bad);
}
