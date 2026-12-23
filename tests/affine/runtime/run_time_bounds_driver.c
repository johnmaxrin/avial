#include "driver_utils.h"
enum { M = 13, N = 5 }; // the shape of the buffers in run_time_bounds.mlir
void size_argument(MR2_T, MR2_T, MR2_T, int64_t);
void start_and_step(MR2_T, MR2_T, int64_t, int64_t);
void max_and_min(MR2_T, MR2_T, int64_t, int64_t);
void guarded(MR2_T, MR2_T, int64_t, int64_t);
void depends_on_time_loop(MR2_T, MR2_T, int64_t);
void two_sizes(MR2_T, MR2_T, MR2_T, int64_t, int64_t);
void own_rows_change(MR2_T, MR2_T, MR2_T, int64_t);
void size_from_time_loop(int32_t *, int32_t *, int64_t, int64_t, int64_t, MR2_T,
                         MR2_T, int64_t, int64_t);
void loaded_size(int32_t *, int32_t *, int64_t, int64_t, int64_t, MR2_T, MR2_T);

typedef float buffer[M][N];
static int rank, bad;

// Node 0 has the results.
static void check(const char *name, int m, int n, buffer got, buffer want) {
  if (rank != 0 || dh_compare(got[0], want[0], M * N, 0.0f, 0.0f) == 0)
    return;
  fprintf(stderr, "%s is wrong for %d, %d\n", name, m, n);
  bad = 1;
}

static void init(buffer x, int mul) { dh_pattern(x[0], M * N, mul, 71); }

static void copy_rows(buffer from, buffer to, int first, int end, int step) {
  for (int i = first; i < end; i += step)
    memcpy(to[i], from[i], sizeof to[i]);
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  buffer a, b, c, wa, wb, wc;
  init(a, 7);

  for (int n = 0; n <= M; n++) {
    init(b, 5), init(wb, 5);
    init(c, 3), init(wc, 3);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < N; j++)
        wc[i][j] = 2 * a[i][N - 1 - j] + a[i][j];
    for (int i = 0; i < n; i++)
      memcpy(wb[i], wc[n - 1 - i], sizeof wb[i]);
    size_argument(MR2(a[0], M, N), MR2(b[0], M, N), MR2(c[0], M, N), n);
    check("size_argument b", 0, n, b, wb);
    check("size_argument c", 0, n, c, wc);
  }

  for (int m = 0; m <= 4; m += 2)
    for (int n = 0; n <= M; n++) {
      init(b, 5), init(wb, 5);
      copy_rows(a, wb, m, n, 3);
      start_and_step(MR2(a[0], M, N), MR2(b[0], M, N), m, n);
      check("start_and_step", m, n, b, wb);

      init(b, 5), init(wb, 5);
      copy_rows(a, wb, 2 * m - 4 > 2 ? 2 * m - 4 : 2, n + 1 < 12 ? n + 1 : 12,
                1);
      max_and_min(MR2(a[0], M, N), MR2(b[0], M, N), 2 * m, n);
      check("max_and_min", 2 * m, n, b, wb);
    }

  for (int m = -6; m <= 6; m += 4)
    for (int n = -2; n <= 40; n += 7) {
      init(b, 5), init(wb, 5);
      copy_rows(a, wb, m > 0 ? m : 0, n < M ? n : M, 1);
      guarded(MR2(a[0], M, N), MR2(b[0], M, N), m, n);
      check("guarded", m, n, b, wb);
    }

  for (int n = 1; n <= M; n += 3) {
    init(a, 7), init(wa, 7);
    init(b, 5), init(wb, 5);
    for (int t = 0; t < n; t++) {
      for (int i = t + 1; i < n; i++)
        for (int j = 0; j < N; j++)
          wb[i][j] += wa[t][j];
      for (int i = 0; i <= t; i++)
        for (int j = 0; j < N; j++)
          wa[i][j] += wb[n - 1][N - 1 - j];
    }
    depends_on_time_loop(MR2(a[0], M, N), MR2(b[0], M, N), n);
    check("depends_on_time_loop a", 0, n, a, wa);
    check("depends_on_time_loop b", 0, n, b, wb);
  }

  init(a, 7);
  for (int n = 0; n <= 6; n++) {
    int32_t size[M] = {0};
    size[M - 1] = n;
    init(b, 5), init(wb, 5);
    copy_rows(a, wb, 0, 2 * n, 1);
    loaded_size(MR1(size, M), MR2(a[0], M, N), MR2(b[0], M, N));
    check("loaded_size", 0, 2 * n, b, wb);
  }

  init(a, 7);
  for (int m = 0; m <= M; m++)
    for (int n = 0; n <= M; n++) {
      init(b, 5), init(wb, 5);
      init(c, 3), init(wc, 3);
      for (int i = 0; i < m; i++)
        wb[i][0] = a[i][1];
      for (int i = 0; i < n; i++)
        wc[i][2] = wb[i][0];
      two_sizes(MR2(a[0], M, N), MR2(b[0], M, N), MR2(c[0], M, N), m, n);
      check("two_sizes b", m, n, b, wb);
      check("two_sizes c", m, n, c, wc);
    }

  for (int n = 0; n <= M; n++) {
    init(b, 5), init(wb, 5);
    init(c, 3), init(wc, 3);
    for (int t = 0; t < n; t++) {
      for (int i = t + 1; i < n; i++)
        for (int j = 0; j < N; j++)
          wb[i][j] += a[t][j];
      for (int i = 0; i < M; i++)
        wc[i][0] += a[t][0];
    }
    own_rows_change(MR2(a[0], M, N), MR2(b[0], M, N), MR2(c[0], M, N), n);
    check("own_rows_change b", 0, n, b, wb);
    check("own_rows_change c", 0, n, c, wc);
  }

  for (int m = 0; m <= 6; m++)
    for (int n = 0; n <= 3; n++) {
      int32_t size[M];
      int k = 8;
      for (int i = 0; i < M; i++)
        size[i] = k;
      init(a, 7), init(wa, 7);
      init(b, 5), init(wb, 5);
      for (int t = 1; t < m; t += 2, k++)
        for (int i = 0; i < M; i++)
          wb[i][0] = wa[M - 1 - i][0];
      for (int t = 0; t < n; t++) {
        for (int i = 0; i < k; i++)
          wa[i][0] = wb[M - 1 - i][0];
        for (int i = 0; i < k; i++)
          wb[i][0] = wa[i][0];
      }
      size_from_time_loop(MR1(size, M), MR2(a[0], M, N), MR2(b[0], M, N), m, n);
      check("size_from_time_loop a", m, n, a, wa);
      check("size_from_time_loop b", m, n, b, wb);
    }

  return dh_finish(rank, bad);
}
