#include "driver_utils.h"
enum { M = 7, K = 5, N = 6 };
void matmul_odd(MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // Quarter-integers: all sums are exact in f32, so summation order can't cause false failures.
  float A[M * K], B[K * N], C[M * N] = {0}, want[M * N] = {0};
  for (int i = 0; i < M * K; i++) A[i] = (float)((i * 7) % 11 - 5) / 4.0f;
  for (int i = 0; i < K * N; i++) B[i] = (float)((i * 5) % 13 - 6) / 4.0f;
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      for (int k = 0; k < K; k++) want[i * N + j] += A[i * K + k] * B[k * N + j];

  matmul_odd(MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));

  // ASSUMPTION: after the call rank 0 holds the full result. If not, gather here first.
  int bad = rank == 0 ? dh_compare(C, want, M * N, 1e-5f, 1e-5f) : 0;
  return dh_finish(rank, bad);
}
