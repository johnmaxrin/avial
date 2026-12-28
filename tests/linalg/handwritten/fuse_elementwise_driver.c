#include "driver_utils.h"
enum { M = 10, N = 6 };
void fuse_elementwise(MR2_T, MR1_T, MR2_T, MR1_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float x[M * N], b[N];
  dh_pattern(x, M * N, 7, 11);
  dh_pattern(b, N, 5, 13);

  // Small whole numbers: every result is exact.
  float want_chain[M * N], want_rows[M] = {0}, want_swapped[N * M];
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      float sum = x[i * N + j] + b[j];
      want_chain[i * N + j] = sum * sum - 1;
      want_rows[i] += x[i * N + j] * b[j];
      want_swapped[j * M + i] = 3 * x[i * N + j] + want_chain[i * N + j];
    }

  float chain[M * N] = {0}, rows[M] = {0}, swapped[N * M] = {0};
  fuse_elementwise(MR2(x, M, N), MR1(b, N), MR2(chain, M, N), MR1(rows, M),
                   MR2(swapped, N, M));

  int bad = 0;
  if (rank == 0) {
    bad += dh_compare(chain, want_chain, M * N, 0.0f, 0.0f);
    bad += dh_compare(rows, want_rows, M, 0.0f, 0.0f);
    bad += dh_compare(swapped, want_swapped, N * M, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
