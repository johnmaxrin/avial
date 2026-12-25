// Checks the results on rank 0, which has all of what a linalg op writes to an
// argument, and those that are copied on every rank.
#include "driver_utils.h"
enum { M = 7, N = 5 };
#define I2(p, m, n) p, p, 0, m, n, n, 1
#define I3(p, m, n) p, p, 0, 1, m, n, (m) * (n), n, 1
#define I2_T int32_t *, int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t
#define I3_T                                                                   \
  int32_t *, int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,  \
      int64_t
void batch_of_one(I3_T, I3_T, I3_T);
void mixed(I2_T, I2_T, I2_T, I2_T);
void copies(I2_T, int32_t *, int32_t *, int64_t, int64_t, int64_t, I2_T);
void idle(I2_T, I2_T);
void written_twice(I2_T, I2_T, I2_T, I2_T);
void in_loop(I2_T, int32_t *, int32_t *, int64_t, I2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int32_t a[M * N], m[M * M], t[M * N], out[M * N], sum;
  int32_t want_t[M * N], want[M * N], want_sum = 0;
  for (int i = 0; i < M * N; i++)
    a[i] = i * 7 % 23 - 11;
  for (int i = 0; i < M * M; i++)
    m[i] = i * 5 % 19 - 9;
  int bad = 0;

  // Twice: the second call must not depend on what the first left behind.
  for (int call = 0; call < 2; call++) {
    for (int i = 0; i < M * N; i++)
      t[i] = out[i] = -100 - rank;
    batch_of_one(I3(a, M, N), I3(t, M, N), I3(out, N, M));
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        want_t[i * N + j] = 2 * a[i * N + j];
        want[j * M + i] = 2 * a[i * N + j] * a[i * N + j];
      }
    if (rank == 0) {
      bad += dh_compare_exact(t, want_t, sizeof(int32_t), M * N);
      bad += dh_compare_exact(out, want, sizeof(int32_t), M * N);
    }

    for (int i = 0; i < M * N; i++)
      t[i] = out[i] = -100 - rank;
    mixed(I2(a, M, N), I2(m, M, M), I2(t, M, N), I2(out, M, N));
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        want[i * N + j] = a[i * N + j] * a[i * N + j];
        for (int k = 0; k < M; k++)
          want[i * N + j] += m[i * M + k] * a[k * N + j] * a[k * N + j];
      }
    if (rank == 0) {
      bad += dh_compare_exact(t, want_t, sizeof(int32_t), M * N);
      bad += dh_compare_exact(out, want, sizeof(int32_t), M * N);
    }

    for (int i = 0; i < M * N; i++)
      out[i] = -100 - rank;
    sum = -100;
    in_loop(I2(a, M, N), &sum, &sum, 0, I2(out, M, N));
    want_sum = 0;
    for (int i = 0; i < M * N; i++) {
      want[i] = 13 * a[i];
      want_sum += want[i];
    }
    bad += dh_compare_exact(out, want, sizeof(int32_t), M * N);
    if (rank == 0)
      bad += dh_compare_exact(&sum, &want_sum, sizeof(int32_t), 1);

    int32_t flat[M * N], last[3 * N], want_last[3 * N], want_first[3 * N];
    for (int i = 0; i < M * N; i++) {
      flat[i] = t[i] = out[i] = -100 - rank;
      want[i] = 4 * a[i] * a[i];
    }
    for (int i = 0; i < 3 * N; i++) {
      last[i] = -100 - rank;
      want_last[i] = 4 * a[4 * N + i];
      want_first[i] = 16 * a[i] * a[i];
    }
    copies(I2(a, M, N), flat, flat, 0, M * N, 1, I2(last, 3, N));
    if (rank == 0) {
      bad += dh_compare_exact(flat, want, sizeof(int32_t), M * N);
      bad += dh_compare_exact(last, want_last, sizeof(int32_t), 3 * N);
    }
    idle(I2(a, M, N), I2(last, 3, N));
    if (rank == 0)
      bad += dh_compare_exact(last, want_first, sizeof(int32_t), 3 * N);

    written_twice(I2(a, M, N), I2(m, M, M), I2(t, M, N), I2(out, M, N));
    for (int i = 0; i < M; i++)
      for (int j = 0; j < N; j++) {
        want_t[i * N + j] = a[i * N + j] * a[i * N + j];
        want[i * N + j] = 0;
        for (int k = 0; k < M; k++)
          want[i * N + j] += m[i * M + k] * 2 * a[k * N + j];
      }
    if (rank == 0) {
      bad += dh_compare_exact(t, want_t, sizeof(int32_t), M * N);
      bad += dh_compare_exact(out, want, sizeof(int32_t), M * N);
    }
  }
  return dh_finish(rank, bad);
}
