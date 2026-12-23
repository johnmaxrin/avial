#include "driver_utils.h"
enum {
  M = 10,
  N = 8,
  L = 15
}; // the shapes of the buffers in unsplit_loops.mlir
void one_row(MR2_T, MR2_T);
void by_columns(MR2_T, MR2_T);
void last_writer(MR2_T, MR2_T);
void memref_op_sum(MR2_T, MR2_T);
void row_of_outer_loop(MR2_T, MR2_T);
void unknown_subscript(MR1_T, int64_t);
void guarded_end(MR1_T, MR1_T);
void columns_between(MR2_T, MR2_T, MR2_T);
void time_loop_second(MR1_T, MR1_T, MR1_T);

static int rank, bad;

static void check(const char *name, const float *got, const float *want,
                  int n) {
  if (dh_compare(got, want, n, 0.0f, 0.0f) == 0)
    return;
  fprintf(stderr, "%s is wrong on rank %d\n", name, rank);
  bad = 1;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[M * N];
  dh_pattern(a, M * N, 7, 23);

  // Every rank holds the full result of a function without split loops.
  {
    float b[M * N] = {0}, want[M * N] = {0};
    for (int j = 0; j < N; j++)
      want[j] = 2 * a[j];
    one_row(MR2(a, M, N), MR2(b, M, N));
    check("one_row", b, want, M * N);
  }
  {
    float b[M * N] = {0};
    by_columns(MR2(a, M, N), MR2(b, M, N));
    check("by_columns", b, a, M * N);
  }
  {
    float b[M * N] = {0}, want[M * N] = {0};
    memcpy(want, a + (M - 1) * N, N * sizeof *a);
    last_writer(MR2(a, M, N), MR2(b, M, N));
    check("last_writer", b, want, M * N);
  }
  {
    float b[M * N] = {0}, want[M * N] = {0};
    for (int i = 0; i < M; i++)
      want[0] += a[i * N];
    memref_op_sum(MR2(a, M, N), MR2(b, M, N));
    check("memref_op_sum", b, want, M * N);
  }
  {
    float in[M * N], b[M * N] = {0}, row[N], want[M * N] = {0};
    memcpy(in, a, sizeof a);
    memcpy(row, a, sizeof row);
    for (int t = 1; t < M; t++) {
      for (int i = 1; i < N; i++)
        want[t * N + i] = want[t * N + i - 1] + row[i];
      for (int i = 1; i < N; i++)
        row[i] = want[t * N + i];
    }
    row_of_outer_loop(MR2(in, M, N), MR2(b, M, N));
    check("row_of_outer_loop", b, want, M * N);
  }
  {
    float b[13], want[13];
    memcpy(b, a, sizeof b);
    memcpy(want, a, sizeof want);
    for (int i = 0; i < 13; i++)
      want[i] += want[i % 4];
    unknown_subscript(MR1(b, 13), 4);
    check("unknown_subscript", b, want, 13);
  }
  {
    float b[L] = {0}, want[L] = {0};
    b[13] = b[14] = want[13] = want[14] = (float)(rank + 1);
    memcpy(want, a, 13 * sizeof *a);
    guarded_end(MR1(a, 13), MR1(b, 13));
    check("guarded_end", b, want, L);
  }

  // columns_between ends with a split loop, so only rank 0 has all of its
  // result. time_loop_second ends with a loop that every rank runs.
  {
    float t[M * N] = {0}, c[M * N] = {0}, want[M * N];
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        const float *row = a + (9 - i) * N;
        want[i * N + j] = 2 * row[j] + (j > 0 ? 2 * row[0] : 0);
      }
    columns_between(MR2(a, M, N), MR2(t, M, N), MR2(c, M, N));
    if (rank == 0)
      check("columns_between", c, want, M * N);
  }
  {
    float b[L] = {0}, c[L] = {0}, want_b[L], want_c[L] = {0};
    for (int i = 0; i < L; i++)
      want_b[i] = 2 * a[i];
    for (int t = 0; t < 4; t++) {
      for (int i = 1; i < L - 1; i++)
        want_c[i] = want_b[i - 1] + want_b[i + 1];
      for (int i = 1; i < L - 1; i++)
        want_b[i] = want_c[i];
    }
    time_loop_second(MR1(a, L), MR1(b, L), MR1(c, L));
    check("time_loop_second, b", b, want_b, L);
    check("time_loop_second, c", c, want_c, L);
  }
  return dh_finish(rank, bad);
}
