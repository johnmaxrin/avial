#include "driver_utils.h"
enum { M = 6, N = 4 };
void chain(MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int bad = 0;
  for (int call = 0; call < 3; call++) {
    float a[M * N], out[M * N] = {0}, want[M * N];
    dh_pattern(a, M * N, 7 + call, 11);
    for (int i = 0; i < M * N; i++)
      want[i] = 2 * a[i] * a[i] - 2 * a[i];
    chain(MR2(a, M, N), MR2(out, M, N));
    if (rank == 0)
      bad += dh_compare(out, want, M * N, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
