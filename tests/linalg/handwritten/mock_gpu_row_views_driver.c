#include "driver_utils.h"
enum { M = 7, K = 5, N = 6 };
void matmul_odd(MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float A[M * K], B[K * N], C[M * N], want[M * N];
  dh_pattern(A, M * K, 7, 11);
  dh_pattern(B, K * N, 5, 13);
  // Rank 0 gets rank 1's rows too.
  int first_row = rank == 0 ? 0 : 4;
  for (int i = 0; i < M * N; i++) {
    C[i] = 9.0f;
    want[i] = i / N < first_row ? 9.0f : 0.0f;
  }
  matmul_odd(MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));
  return dh_finish_host(rank, 0, dh_compare(C, want, M * N, 0.0f, 0.0f));
}
