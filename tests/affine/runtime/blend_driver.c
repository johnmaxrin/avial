#include "driver_utils.h"

#define I32_MR1 int32_t *, int32_t *, int64_t, int64_t, int64_t
typedef void Kernel(I32_MR1, I32_MR1, I32_MR1);
extern Kernel blend, blend_reversed, blend_dependent, blend_recurrence;

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  Kernel *kernels[] = {blend, blend_reversed, blend_dependent};
  // Remote tasks must use logical node zero's version even when their
  // caller's storage differs. Delivery must leave that storage intact.
  for (int tag = 0; tag <= (size > 1); ++tag) {
    for (int t = 0; t < 3; ++t) {
      int32_t a[64], b[64] = {0}, c[64] = {0};
      for (int i = 0; i < 64; ++i)
        a[i] = i + 1 + 100 * tag * rank;
      kernels[t](MR1(a, 64), MR1(b, 64), MR1(c, 64));
      for (int i = 0; i < 64; ++i)
        if (a[i] != i + 1 + 100 * tag * rank) {
          fprintf(stderr, "blend case %d changed input on rank %d at %d\n", t,
                  rank, i);
          bad = 1;
          break;
        }
      if (rank != 0)
        continue;
      for (int i = 0; i < 64; ++i) {
        int j = kernels[t] == blend_dependent ? 63 - i : i;
        int want_b = j + 1;
        int want_c = i + 1;
        if (b[i] != want_b || c[i] != want_c) {
          fprintf(stderr, "blend case %d at %d got %d,%d expected %d,%d\n", t,
                  i, b[i], c[i], want_b, want_c);
          bad = 1;
          break;
        }
      }
    }
  }
  int32_t a[64], b[64] = {0}, c[64] = {0};
  for (int i = 0; i < 64; ++i)
    a[i] = i + 1;
  blend_recurrence(MR1(a, 64), MR1(b, 64), MR1(c, 64));
  if (rank == 0) {
    int sum = 0;
    for (int i = 0; i < 64; ++i) {
      if (i)
        sum += i + 1;
      if (b[i] != i + 1 || c[i] != sum) {
        fprintf(stderr, "blend recurrence at %d got %d,%d expected %d,%d\n", i,
                b[i], c[i], i + 1, sum);
        bad = 1;
        break;
      }
    }
  }
  return dh_finish(rank, bad);
}
