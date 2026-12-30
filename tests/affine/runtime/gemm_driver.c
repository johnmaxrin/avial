#include "driver_utils.h"
enum { M = 13, K = 7, N = 11 }; // the loop bounds in gemm.mlir
void matmul(int32_t, int32_t, int32_t, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float A[M * K], B[K * N], C[M * N], want[M * N];
  dh_pattern(A, M * K, 7, 11);
  dh_pattern(B, K * N, 5, 13);
  // The kernel must overwrite C: what it does not reach stays wrong.
  for (int i = 0; i < M * N; i++)
    C[i] = 1000.0f;
  dh_matmul_ref(A, B, want, M, K, N);

  matmul(M, N, K, MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));

  // Rank 0 holds the full result.
  int bad = rank == 0 ? dh_compare(C, want, M * N, 0.0f, 0.0f) : 0;
  // A second call with all ones must fill every result with exactly K.
  for (int i = 0; i < M * K; ++i)
    A[i] = 1.0f;
  for (int i = 0; i < K * N; ++i)
    B[i] = 1.0f;
  matmul(M, N, K, MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));
  if (rank == 0)
    for (int i = 0; i < M * N; ++i)
      if (C[i] != K) {
        fprintf(stderr, "all-ones GEMM C[%d] got %g, expected %d\n", i, C[i],
                K);
        bad = 1;
      }
  return dh_finish(rank, bad);
}
