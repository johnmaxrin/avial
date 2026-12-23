#include "driver_utils.h"
enum { M = 10, N = 8 }; // the shape of most buffers in split_loops.mlir
void step_two(MR2_T, MR2_T);
void step_past_end(MR1_T, MR1_T);
void step_changes(MR1_T, MR1_T, MR1_T);
void index_as_value(MR2_T, MR2_T);
void sliding_window(MR2_T, MR2_T);
void reversed_4d(MR2_T, MR2_T);
void fixed_row(MR2_T);
void triangle(MR2_T, MR2_T);
void global_in_loop(MR2_T, MR2_T);
void through_cast(MR2_T, MR2_T);
void own_rows_of_view(MR2_T);
void view_of_row(MR2_T, MR2_T);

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

  float a[M * N];
  dh_pattern(a, M * N, 7, 23);
  {
    float b[M * N] = {0}, want[M * N] = {0};
    for (int i = 0; i < M; i += 2)
      want[i * N] = 2 * a[i * N];
    step_two(MR2(a, M, N), MR2(b, M, N));
    check("step_two", b, want, M * N);
  }
  {
    // The element after the 11 rows differs on each rank: none may receive
    // another's.
    float b[12] = {0}, want[12] = {0};
    b[11] = want[11] = (float)(rank + 1);
    for (int i = 0; i < 12; i += 5)
      want[i] = 2 * a[i];
    step_past_end(MR1(a, 11), MR1(b, 11));
    check("step_past_end", b, want, 12);
    if (b[11] != (float)(rank + 1)) {
      fprintf(stderr, "step_past_end wrote after the buffer\n");
      bad = 1;
    }
  }
  {
    float b[13] = {0}, c[13] = {0}, want[13] = {0};
    for (int i = 0; i < 13; i += 3)
      want[i] = 2 * a[i];
    step_changes(MR1(a, 13), MR1(b, 13), MR1(c, 13));
    check("step_changes", c, want, 13);
  }
  {
    float b[M * N] = {0}, want[M * N] = {0};
    for (int i = 0; i < M; i++)
      want[i * N] = a[i * N] + i;
    index_as_value(MR2(a, M, N), MR2(b, M, N));
    check("index_as_value", b, want, M * N);
  }
  {
    float b[M * N] = {0}, want[M * N] = {0};
    for (int i = 0; i < M; i++)
      for (int j = 0; j < 3; j++)
        want[i * N] += a[i + j];
    sliding_window(MR2(a, M, N), MR2(b, M, N));
    check("sliding_window", b, want, M * N);
  }
  {
    float b[M * N] = {0}, want[M * N] = {0};
    for (int i = 0; i < M; i++)
      for (int l = 0; l < 2; l++)
        want[i * N + l] = a[(9 - i) * N + l];
    reversed_4d(MR2(a, M, N), MR2(b, M, N));
    check("reversed_4d", b, want, M * N);
  }
  {
    float b[M * N], want[M * N];
    memcpy(b, a, sizeof a);
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++)
        want[i * N + j] = a[i * N + j] + (i > 0 ? a[j] : 0);
    fixed_row(MR2(b, M, N));
    check("fixed_row", b, want, M * N);
  }
  {
    float b[N * N] = {0}, want[N * N] = {0};
    for (int i = 0; i < N; i++)
      for (int j = 0; j <= i; j++)
        want[i * N + j] = a[(i - j) * N + i];
    triangle(MR2(a, N, N), MR2(b, N, N));
    check("triangle", b, want, N * N);
  }
  {
    float b[M * N] = {0}, want[M * N] = {0};
    for (int i = 0; i < M; i++)
      want[i * N] = a[(9 - i) * N] * a[(9 - i) * N];
    global_in_loop(MR2(a, M, N), MR2(b, M, N));
    check("global_in_loop", b, want, M * N);
  }
  {
    float b[M * N] = {0}, c[M * N] = {0}, want[M * N];
    for (int i = 0; i < M; i++)
      memcpy(want + i * N, a + (9 - i) * N, N * sizeof *a);
    through_cast(MR2(a, M, N), MR2(b, M, N));
    check("through_cast", b, want, M * N);
    view_of_row(MR2(a, M, N), MR2(c, M, N));
    check("view_of_row", c, want, M * N);
  }
  {
    float b[M * N], want[M * N];
    memcpy(b, a, sizeof a);
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++)
        want[i * N + j] = a[i * N + j] + (i >= 2 && i < 9 ? 7 : 0);
    own_rows_of_view(MR2(b, M, N));
    check("own_rows_of_view", b, want, M * N);
  }
  return dh_finish(rank, bad);
}
