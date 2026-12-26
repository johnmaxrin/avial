#include "driver_utils.h"

extern void moving_column(int32_t *, int32_t *, int64_t, int64_t, int64_t,
                          int64_t, int64_t, int64_t, int64_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  enum { rows = 7, cols = 3 };
  const int bounds[] = {0, 1, 4, rows};
  for (unsigned b = 0; b < sizeof(bounds) / sizeof(bounds[0]); ++b) {
    for (int col = 0; col < cols; ++col) {
      int n = bounds[b];
      int32_t a[rows * cols], expected[rows * cols];
      for (int i = 0; i < rows * cols; ++i) {
        a[i] = i + 1000 * rank;
        expected[i] = n ? i : a[i];
      }
      for (int t = 0; t < n; ++t)
        for (int i = t; i < n; ++i) {
          int k = i * cols + col;
          expected[k] = 42 - expected[k];
        }
      moving_column(MR2(a, rows, cols), n, col);
      for (int i = 0; i < rows * cols; ++i)
        if (a[i] != expected[i]) {
          fprintf(stderr, "rank %d n=%d col=%d at %d got %d expected %d\n",
                  rank, n, col, i, a[i], expected[i]);
          bad = 1;
          break;
        }
    }
  }
  return dh_finish(rank, bad);
}
