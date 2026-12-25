#include "driver_utils.h"
enum { N = 13, K = 7, W = 5, STEPS = 6 }; // the loop bounds in broadcast.mlir
void shifted_range(MR1_T, MR1_T, MR1_T);
void serial_between(MR1_T, MR1_T, MR1_T);
void second_reader(MR2_T, MR2_T, MR2_T, MR2_T);
void in_place(MR1_T, MR1_T);
void part_of_row(MR2_T, MR2_T);
void next_row(MR2_T, MR2_T, MR2_T);
void next_iteration(MR1_T, MR1_T, MR1_T);
void through_select(MR1_T, MR1_T, MR1_T, int32_t);
void through_if(MR1_T, MR1_T, MR1_T, int32_t);
void through_iter_arg(MR1_T, MR1_T, MR1_T);
void through_call(MR1_T, MR1_T, MR1_T);
void through_pointer(MR1_T, MR1_T, MR1_T);

static int rank, bad;

// Rank 0 holds the full result.
static void check(const char *name, const float *got, const float *want,
                  int n) {
  if (rank != 0 || dh_compare(got, want, n, 0.0f, 0.0f) == 0)
    return;
  fprintf(stderr, "%s is wrong\n", name);
  bad = 1;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N];
  dh_pattern(a, N, 7, 23);
  {
    float b[N] = {0}, c[N] = {0}, want[N] = {0};
    for (int i = 6; i < N; i++)
      want[i] = 4 * a[i];
    shifted_range(MR1(a, N), MR1(b, N), MR1(c, N));
    check("shifted_range", c, want, N);
  }
  {
    float b[N] = {0}, c[N] = {0}, want[N], sum = 0;
    for (int i = 0; i < N; i++) {
      sum += 2 * a[i];
      want[i] = 2 * sum;
    }
    serial_between(MR1(a, N), MR1(b, N), MR1(c, N));
    check("serial_between", c, want, N);
  }
  {
    float b[N] = {0}, want[N];
    for (int i = 0; i < N; i++)
      want[i] = (i < 6 ? 2 : 4) * a[i];
    in_place(MR1(a, N), MR1(b, N));
    check("in_place", b, want, N);
  }
  {
    float m[K * K], t[K * K] = {0}, c[K * K] = {0}, d[K * K] = {0};
    float twice[K * K], want_c[K * K], want_d[K * K];
    dh_pattern(m, K * K, 7, 11);
    for (int i = 0; i < K * K; i++) {
      twice[i] = 2 * m[i];
      want_c[i] = 4 * m[i];
    }
    dh_matmul_ref(m, twice, want_d, K, K, K);
    second_reader(MR2(m, K, K), MR2(t, K, K), MR2(c, K, K), MR2(d, K, K));
    check("second_reader, first result", c, want_c, K * K);
    check("second_reader, second result", d, want_d, K * K);
  }
  {
    float m[N * W], b[N * W] = {0}, want[N * W];
    dh_pattern(m, N * W, 7, 31);
    for (int i = 0; i < N; i++)
      for (int j = 0; j < W; j++)
        want[i * W + j] = (i >= 6 && j >= 1 && j < 3 ? 1 : 2) * m[i * W + j];
    part_of_row(MR2(m, N, W), MR2(b, N, W));
    check("part_of_row", b, want, N * W);
  }
  {
    // Row N of t is only read.
    float m[N * W], t[(N + 1) * W], c[N * W] = {0}, want[N * W];
    dh_pattern(m, N * W, 7, 31);
    dh_pattern(t, (N + 1) * W, 5, 17);
    for (int i = 0; i < N * W; i++)
      want[i] = i + W < N * W ? 2 * m[i + W] : t[i + W];
    next_row(MR2(m, N, W), MR2(t, N + 1, W), MR2(c, N, W));
    check("next_row", c, want, N * W);
  }
  {
    float b[N + 2] = {0}, c[N + 2], d[N + 2] = {0};
    float want_b[N + 2] = {0}, want_c[N + 2], want_d[N + 2] = {0};
    dh_pattern(c, N + 2, 7, 23);
    memcpy(want_c, c, sizeof c);
    for (int t = 0; t < STEPS; t++) {
      for (int i = 1; i <= N; i++)
        want_b[i] = want_c[i - 1] + want_c[i + 1];
      for (int i = 1; i <= N; i++)
        want_c[i] = want_b[i];
    }
    for (int i = 1; i <= N; i++)
      want_d[i] = 2 * want_b[i];
    next_iteration(MR1(b, N + 2), MR1(c, N + 2), MR1(d, N + 2));
    check("next_iteration, c", c, want_c, N + 2);
    check("next_iteration, d", d, want_d, N + 2);
  }
  {
    float want[N];
    for (int i = 0; i < N; i++)
      want[i] = a[i] + 2 * a[0];
    float b[N] = {0}, c[N] = {0};
    through_select(MR1(a, N), MR1(b, N), MR1(c, N), 1);
    check("through_select", c, want, N);
    float b2[N] = {0}, c2[N] = {0};
    through_if(MR1(a, N), MR1(b2, N), MR1(c2, N), 1);
    check("through_if", c2, want, N);
    float b3[N] = {0}, c3[N] = {0};
    through_iter_arg(MR1(a, N), MR1(b3, N), MR1(c3, N));
    check("through_iter_arg", c3, want, N);
    float first[1] = {0}, c4[N] = {0};
    through_call(MR1(a, N), MR1(first, 1), MR1(c4, N));
    check("through_call", c4, want, N);
    float b5[N] = {0}, c5[N] = {0};
    through_pointer(MR1(a, N), MR1(b5, N), MR1(c5, N));
    check("through_pointer", c5, want, N);
  }
  return dh_finish(rank, bad);
}
