// Calls the functions of gpu_residency.mlir and checks their results. The
// caller changes its buffers between the calls, as it may at any time.
#include "driver_utils.h"

void chain(MR2_T, MR2_T);
void host_between(MR2_T, MR2_T, float);
void views(MR2_T, MR2_T);
void loop(MR2_T, MR2_T, float);
void padded(MR2_T, MR2_T, float);
void part(MR2_T, MR2_T, float);

enum { N = 8 };
static float a[N * N], o[N * N], want[N * N];
static int rank, bad;

// New contents on every rank; `n` makes them differ from call to call.
static void fill(int n) {
  dh_pattern(a, N * N, 7 + 2 * n, 23);
  dh_pattern(o, N * N, 5 + 2 * n, 19);
}

// Rank 0 has the results.
static void check(const char *what, const float *got, int elements) {
  if (rank != 0 || !dh_compare(got, want, elements, 0.0f, 0.0f))
    return;
  fprintf(stderr, "in %s\n", what);
  bad = 1;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const float weights[N] = {1, 2, 3, 4, 4, 3, 2, -1};

  for (int call = 0; call < 3; call++) {
    fill(call);
    for (int i = 0; i < N * N; i++) {
      float t = a[i] + weights[i % N];
      want[i] = t * weights[i % N] - t;
    }
    chain(MR2(a, N, N), MR2(o, N, N));
    check("chain", o, N * N);
  }

  fill(3);
  for (int i = 0; i < N * N; i++)
    want[i] = i == 3 ? 49.0f : (a[i] + a[i]) * (a[i] + a[i]);
  host_between(MR2(a, N, N), MR2(o, N, N), 7.0f);
  check("host_between", o, N * N);
  want[0] = 49.0f;
  check("host_between's input", a, 1);

  fill(4);
  for (int i = 0; i < 4 * N; i++) {
    float middle = i < 2 * N ? 2 * o[i + 2 * N] : a[i + 2 * N];
    want[i] = middle * middle;
  }
  views(MR2(a, N, N), MR2(o, 4, N));
  check("views", o, 4 * N);

  fill(5);
  for (int i = 0; i < N * N; i++)
    want[i] = i % (N + 1) == 0 && i / N < 3 ? 18.0f : 2 * a[i];
  loop(MR2(a, N, N), MR2(o, N, N), 9.0f);
  check("loop", o, N * N);

  fill(6);
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++) {
      int inside = i >= 1 && i <= 6 && j >= 1 && j <= 6;
      float p = inside ? 2 * a[(i - 1) * 6 + j - 1] : 0.0f;
      want[i * N + j] = p * p;
    }
  padded(MR2(a, 6, 6), MR2(o, N, N), 0.0f);
  check("padded", o, N * N);

  fill(7);
  for (int i = 0; i < N * N; i++) {
    int row = i / N;
    float p = row >= 2 && row <= 5 ? 2 * a[i - 2 * N] : 3.0f;
    want[i] = p * p;
  }
  part(MR2(a, 4, N), MR2(o, N, N), 3.0f);
  check("part", o, N * N);
  return dh_finish(rank, bad);
}
