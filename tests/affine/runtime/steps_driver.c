#include "driver_utils.h"

#define I32_MR2                                                                \
  int32_t *, int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t
extern void steps(I32_MR2, I32_MR2, I32_MR2);
extern void steps_reversed(I32_MR2, I32_MR2, I32_MR2, int64_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  // First check identical data. Then tag the two equal shares by rank to
  // distinguish actual remote writes from copies computed entirely on root.
  const int bounds[] = {12, 0, 1, 7, 12};
  for (int tag = 0; tag <= (size == 2); ++tag) {
    for (int t = 0; t < 5; ++t) {
      int32_t a[96], b[96], c[96];
      int n = bounds[t];
      if (tag && n != 12)
        continue;
      for (int i = 0; i < 96; ++i) {
        a[i] = 1 + i + 1000 * tag * rank;
        b[i] = -1 - i;
        c[i] = -2;
      }
      if (t == 0)
        steps(MR2(a, 12, 8), MR2(b, 12, 8), MR2(c, 12, 8));
      else
        steps_reversed(MR2(a, 12, 8), MR2(b, 12, 8), MR2(c, 12, 8), n);
      if (rank != 0)
        continue;
      for (int i = 0; i < 96; ++i) {
        int row = i / 8, col = i % 8;
        int x = 1 + i + 1000 * tag * (row >= 6) + (t ? row : 0);
        int want_b = row < n && row % 3 == 0 ? x : -1 - i;
        int want_c = 1 + i + 1000 * tag * (col >= 4);
        if (b[i] != want_b || c[i] != want_c) {
          fprintf(stderr, "steps case %d at %d got %d,%d expected %d,%d\n", t,
                  i, b[i], c[i], want_b, want_c);
          bad = 1;
          break;
        }
      }
    }
  }
  return dh_finish(rank, bad);
}
