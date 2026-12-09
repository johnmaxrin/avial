#include "driver_utils.h"

enum { M = 5, K = 3, N = 4 };
void matmul_relu(MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // Sentinels: the kernel fills tmp and overwrites out, so stale 99s mean a
  // missing write or gather.
  float a[M * K], b[K * N], tmp[M * N], out[M * N];
  float want[M * N] = {0};
  for (int i = 0; i < M * N; ++i)
    tmp[i] = out[i] = 99.0f;
  dh_pattern(a, M * K, 3, 7);
  dh_pattern(b, K * N, 5, 9);
  dh_matmul_ref(a, b, want, M, K, N);
  for (int i = 0; i < M * N; ++i)
    if (want[i] < 0.0f)
      want[i] = 0.0f;

  matmul_relu(MR2(a, M, K), MR2(b, K, N), MR2(tmp, M, N), MR2(out, M, N));

  int bad = rank == 0 ? dh_compare(out, want, M * N, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
