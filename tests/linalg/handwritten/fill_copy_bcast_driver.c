#include "driver_utils.h"
enum { M = 8, K = 5, N = 4 };
void fill_copy_bcast(MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float x[M * K], src[K * N], b[K * N], out[M * N] = {0};
  float b_want[K * N], want[M * N] = {0};
  dh_pattern(x, M * K, 7, 11);
  // Sentinel src/b: if the fill doesn't run in full on every rank, b keeps 99s
  // and the per-rank b check fails.
  for (int i = 0; i < K * N; i++) {
    src[i] = 99.0f;
    b[i] = 99.0f;
    b_want[i] = 2.0f;
  }

  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      for (int k = 0; k < K; k++)
        want[i * N + j] += x[i * K + k] * 2.0f;

  fill_copy_bcast(MR2(x, M, K), MR2(src, K, N), MR2(b, K, N), MR2(out, M, N));

  int bad = dh_compare(b, b_want, K * N, 0.0f, 0.0f);
  if (rank == 0)
    bad += dh_compare(out, want, M * N, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
