#include "driver_utils.h"
enum { M = 7, K = 5, N = 6 };
void matmul_odd(MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float A[M * K], B[K * N], C[M * N] = {0}, want[M * N] = {0};
  dh_pattern(A, M * K, 7, 11);
  dh_pattern(B, K * N, 5, 13);
  dh_matmul_ref(A, B, want, M, K, N);

  matmul_odd(MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));

  // Rank 0 holds the gathered full result C (by DHIR lowering contract).
  int bad = rank == 0 ? dh_compare(C, want, M * N, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
