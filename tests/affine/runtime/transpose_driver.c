#include "driver_utils.h"
enum { M = 13, N = 11 }; // the loop bounds in transpose.mlir
void transpose(MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N * M], b[M * N] = {0}, want[M * N];
  dh_pattern(a, N * M, 7, 149);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      want[i * N + j] = a[j * M + i];

  transpose(MR2(a, N, M), MR2(b, M, N));

  // Rank 0 holds the full result.
  int bad = rank == 0 ? dh_compare(b, want, M * N, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
