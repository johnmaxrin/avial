#include "driver_utils.h"
enum { R = 6, C = 8, M = 4 };
#define MR1I64_T int64_t *, int64_t *, int64_t, int64_t, int64_t
void argmax_rows(MR2_T, MR1_T, MR1I64_T);
void argmax_rows_bcast(MR2_T, MR1_T, MR1I64_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // Every row has a single maximum, and no row's is at column 0 (the fill
  // value of idx).
  float x[R * C];
  dh_pattern(x, R * C, 5, 29);
  float want_vals[R], want_out[M * R];
  int64_t want_idx[R];
  for (int r = 0; r < R; r++) {
    want_vals[r] = x[r * C];
    want_idx[r] = 0;
    for (int c = 1; c < C; c++)
      if (x[r * C + c] > want_vals[r]) {
        want_vals[r] = x[r * C + c];
        want_idx[r] = c;
      }
  }
  for (int i = 0; i < M; i++)
    for (int j = 0; j < R; j++)
      want_out[i * R + j] = want_vals[j] + (float)want_idx[j] + (float)i;

  // Without a broadcast, rank 0 holds the gathered outputs.
  float vals[R] = {0};
  int64_t idx[R] = {0};
  argmax_rows(MR2(x, R, C), MR1(vals, R), MR1(idx, R));
  int bad = 0;
  if (rank == 0) {
    bad += dh_compare(vals, want_vals, R, 0.0f, 0.0f);
    bad += dh_compare_exact(idx, want_idx, sizeof(int64_t), R);
  }

  // A root-only consumer has no peer visibility requirement. Exercise
  // the stronger contract separately with the split consumer.
  float bvals[R] = {0}, out[M * R] = {0};
  int64_t bidx[R] = {0};
  argmax_rows_bcast(MR2(x, R, C), MR1(bvals, R), MR1(bidx, R), MR2(out, M, R));
  if (rank == 0 || (argc == 2 && !strcmp(argv[1], "--check-peers"))) {
    bad += dh_compare(bvals, want_vals, R, 0.0f, 0.0f);
    bad += dh_compare_exact(bidx, want_idx, sizeof(int64_t), R);
  }
  if (rank == 0)
    bad += dh_compare(out, want_out, M * R, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
