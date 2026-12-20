#include "driver_utils.h"
enum { M = 13, N = 11 }; // the loop bounds in matvec.mlir
void matvec(MR2_T, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[M * N], x[N], y[M] = {0}, want[M];
  dh_pattern(a, M * N, 7, 31);
  dh_pattern(x, N, 5, 13);
  dh_matmul_ref(a, x, want, M, N, 1);

  matvec(MR2(a, M, N), MR1(x, N), MR1(y, M));

  // Rank 0 holds the full result.
  int bad = rank == 0 ? dh_compare(y, want, M, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
