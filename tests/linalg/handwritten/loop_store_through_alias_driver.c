#include "driver_utils.h"
#include <stdbool.h>
enum { N = 16 };
void through_select(MR1_T, MR1_T, MR1_T, MR1_T, bool);
void through_if(MR1_T, MR1_T, MR1_T, MR1_T, bool);

static void reset(float *a, float *b, float *y) {
  for (int i = 0; i < N; i++)
    a[i] = b[i] = y[i] = -1;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // y = a + a with a = 7 everywhere; the results are gathered to rank 0.
  float x[N], a[N], b[N], y[N], want[N];
  for (int i = 0; i < N; i++) {
    x[i] = (float)(i + 1);
    want[i] = 14;
  }
  reset(a, b, y);
  through_select(MR1(x, N), MR1(a, N), MR1(b, N), MR1(y, N), true);
  if (rank == 0)
    bad += dh_compare(y, want, N, 0, 0);
  reset(a, b, y);
  through_if(MR1(x, N), MR1(a, N), MR1(b, N), MR1(y, N), true);
  if (rank == 0)
    bad += dh_compare(y, want, N, 0, 0);
  return dh_finish(rank, bad);
}
