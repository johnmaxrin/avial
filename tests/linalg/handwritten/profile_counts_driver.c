// Runs matmul_odd once (checked), then 3 timed calls with the profiler's
// counters reset before them (dh_bench_begin), and prints the profile.
#include "driver_utils.h"
enum { M = 7, K = 5, N = 6, ITERS = 3 };
void matmul_odd(MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float A[M * K], B[K * N], C[M * N] = {0}, want[M * N] = {0};
  dh_pattern(A, M * K, 7, 11);
  dh_pattern(B, K * N, 5, 13);
  dh_matmul_ref(A, B, want, M, K, N);

  double first_start = MPI_Wtime();
  matmul_odd(MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));
  double first_ms = (MPI_Wtime() - first_start) * 1e3;
  int bad = rank == 0 ? dh_compare(C, want, M * N, 0.0f, 0.0f) : 0;

  dh_bench_t bench;
  dh_bench_begin(&bench, first_ms);
  for (int it = 0; it < ITERS; it++) {
    double start = MPI_Wtime();
    matmul_odd(MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));
    dh_bench_add(&bench, (MPI_Wtime() - start) * 1e3);
  }
  dh_bench_end(rank, &bench);
  return dh_finish(rank, bad);
}
