#include "driver_utils.h"
enum { M = 2, K = 3, N = 4 };
void matmul_small(MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[M * K], b[K * N], c[M * N] = {0}, want[M * N] = {0};
  dh_pattern(a, M * K, 7, 11);
  dh_pattern(b, K * N, 5, 13);
  dh_matmul_ref(a, b, want, M, K, N);

  matmul_small(MR2(a, M, K), MR2(b, K, N), MR2(c, M, N));

  int bad = rank == 0 ? dh_compare(c, want, M * N, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
