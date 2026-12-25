#include "driver_utils.h"
#include <stdbool.h>
enum { N = 16, NN = N * N };
void select_sum(MR2_T, MR2_T, bool, MR2_T);
void pick(MR2_T, MR2_T, bool, MR2_T);
void helper(bool, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  static float a[NN], a_copy[NN], b[NN], mm[NN], out[NN], want[NN];
  dh_pattern(a, NN, 7, 9);
  dh_pattern(b, NN, 5, 7);
  dh_matmul_ref(a, b, mm, N, N, N);

  int bad = 0;
  for (int c = 0; c <= 1; c++) {
    select_sum(MR2(a, N, N), MR2(b, N, N), c, MR2(out, N, N));
    for (int i = 0; i < NN; i++)
      want[i] = (c ? a[i] + b[i] : a[i] * b[i]) + ((a[i] + a[i]) + a[i]);
    if (rank == 0)
      bad += dh_compare(out, want, NN, 0.0f, 0.0f);

    // With c == 0, pick writes out[0][0] into its first argument in place
    // (one-shot-bufferize treats arguments as writable), so it gets a copy.
    memcpy(a_copy, a, sizeof a);
    pick(MR2(a_copy, N, N), MR2(b, N, N), c, MR2(out, N, N));
    for (int i = 0; i < NN; i++)
      want[i] = c ? mm[i] : a[i];
    want[0] = mm[0];
    if (rank == 0)
      bad += dh_compare(out, want, NN, 0.0f, 0.0f);

    helper(c, MR1(a, N), MR1(out, N));
    for (int i = 0; i < N; i++)
      want[i] = c ? a[i] + a[i] : a[i];
    if (rank == 0)
      bad += dh_compare(out, want, N, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
