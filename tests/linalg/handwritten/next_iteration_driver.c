// Checks the results on rank 0, which has all of what a linalg op writes to an
// argument.
#include "driver_utils.h"
enum { N = 8, C = 4, WINDOWS = 4 };
#define I1(p, n) p, p, 0, n, 1
#define I2(p, m, n) p, p, 0, m, n, n, 1
#define I1_T int32_t *, int32_t *, int64_t, int64_t, int64_t
#define I2_T int32_t *, int32_t *, int64_t, int64_t, int64_t, int64_t, int64_t
#define I0_T int32_t *, int32_t *, int64_t
void sliding(I1_T, I1_T);
void sliding_copy(I1_T, I1_T);
void swapped(I2_T, I2_T, I0_T);
void time_steps(I2_T, I2_T, I0_T);

// to = m * from + (add ? to : 0); returns the sum of its elements.
static int32_t multiply(const int32_t *m, const int32_t *from, int32_t *to,
                        int add) {
  int32_t sum = 0;
  for (int i = 0; i < N; i++)
    for (int j = 0; j < C; j++) {
      int32_t acc = add ? to[i * C + j] : 0;
      for (int k = 0; k < N; k++)
        acc += m[i * N + k] * from[k * C + j];
      to[i * C + j] = acc;
      sum += acc;
    }
  return sum;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int32_t a[N], u[N], want[N], t[2 * N] = {0};
  for (int i = 0; i < N; i++)
    a[i] = i + 1;
  for (int w = 0; w < WINDOWS; w++) {
    for (int i = 0; i < N; i++)
      want[i] = t[w + i] + a[i];
    for (int i = 0; i < N; i++)
      t[w + i] = want[i] + a[i];
  }

  int32_t m[N * N], in[N * C], x[N * C], y[N * C] = {0}, sum;
  for (int i = 0; i < N * N; i++)
    m[i] = i * 5 % 7 - 3;
  for (int i = 0; i < N * C; i++)
    x[i] = in[i] = i % 5 - 2;
  int32_t want_swapped = 0, want_steps = 0;
  for (int i = 0; i < 4; i++)
    want_swapped = i % 2 ? multiply(m, y, x, 1) : multiply(m, x, y, 1);
  for (int i = 0; i < N * C; i++) {
    x[i] = in[i];
    want_steps += in[i];
  }
  for (int i = 0; i < 3; i++)
    want_steps += i % 2 ? multiply(m, y, x, 0) : multiply(m, x, y, 0);

  int bad = 0;
  void (*windows[])(I1_T, I1_T) = {sliding, sliding_copy};
  for (int k = 0; k < 2; k++) {
    for (int i = 0; i < N; i++)
      u[i] = -100 - rank;
    windows[k](I1(a, N), I1(u, N));
    if (rank == 0)
      bad += dh_compare_exact(u, want, sizeof(int32_t), N);
  }
  sum = -100 - rank;
  swapped(I2(m, N, N), I2(in, N, C), &sum, &sum, 0);
  if (rank == 0)
    bad += dh_compare_exact(&sum, &want_swapped, sizeof(int32_t), 1);
  sum = -100 - rank;
  time_steps(I2(m, N, N), I2(in, N, C), &sum, &sum, 0);
  if (rank == 0)
    bad += dh_compare_exact(&sum, &want_steps, sizeof(int32_t), 1);
  return dh_finish(rank, bad);
}
