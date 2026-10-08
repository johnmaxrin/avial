#include "driver_utils.h"

enum { M = 5, K = 3, N = 4 };
void matmul_relu(MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[M * K], b[K * N], tmp[M * N] = {0}, out[M * N] = {0};
  float want[M * N] = {0};
  for (int i = 0; i < M * K; ++i)
    a[i] = (float)((i * 3) % 7 - 3) / 4.0f;
  for (int i = 0; i < K * N; ++i)
    b[i] = (float)((i * 5) % 9 - 4) / 4.0f;
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      for (int k = 0; k < K; ++k)
        want[i * N + j] += a[i * K + k] * b[k * N + j];
      if (want[i * N + j] < 0.0f)
        want[i * N + j] = 0.0f;
    }
  }

  matmul_relu(MR2(a, M, K), MR2(b, K, N), MR2(tmp, M, N), MR2(out, M, N));

  int bad = rank == 0 ? dh_compare(out, want, M * N, 1e-5f, 1e-5f) : 0;
  return dh_finish(rank, bad);
}
