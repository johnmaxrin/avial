#include "driver_utils.h"
enum { M = 13, N = 11 }; // stencil_2d.mlir computes the interior points
void stencil_2d(MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[M * N], b[M * N] = {0}, want[M * N] = {0};
  dh_pattern(a, M * N, 7, 149);
  for (int i = 1; i < M - 1; i++)
    for (int j = 1; j < N - 1; j++)
      want[i * N + j] = a[(i - 1) * N + j] + a[(i + 1) * N + j] +
                        a[i * N + j - 1] + a[i * N + j + 1];

  stencil_2d(MR2(a, M, N), MR2(b, M, N));

  // Rank 0 holds the full result.
  int bad = rank == 0 ? dh_compare(b, want, M * N, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
