#include "driver_utils.h"
enum { K = 8, N = 13 }; // the loop bounds in partly_split_time_loops.mlir
void one_inner_loop(MR1_T, MR2_T);
void split_then_serial(MR1_T, MR1_T);
void store_between(MR1_T, MR1_T);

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

  {
    float a[K], b[4 * K] = {0}, want_a[K], want_b[4 * K];
    dh_pattern(a, K, 7, 23);
    memcpy(want_a, a, sizeof a);
    for (int t = 0; t < 4; t++) {
      memcpy(want_b + t * K, want_a, sizeof want_a);
      for (int i = 0; i < K; i++)
        want_a[i] = 2 * want_b[t * K + 7 - i];
    }
    one_inner_loop(MR1(a, K), MR2(b, 4, K));
    check("one_inner_loop, a", a, want_a, K);
    check("one_inner_loop, b", b, want_b, 4 * K);
  }
  {
    float a[N], b[N] = {0}, want_a[N], want_b[N];
    dh_pattern(a, N, 7, 23);
    memcpy(want_a, a, sizeof a);
    for (int t = 0; t < 3; t++) {
      for (int i = 0; i < N; i++)
        want_b[i] = want_a[12 - i];
      for (int i = 1; i < N; i++)
        want_a[i] = want_a[i - 1] + want_b[i];
    }
    split_then_serial(MR1(a, N), MR1(b, N));
    check("split_then_serial, a", a, want_a, N);
    check("split_then_serial, b", b, want_b, N);
  }
  {
    float a[N], s[1] = {0}, want_a[N], want_s[1];
    dh_pattern(a, N, 7, 23);
    memcpy(want_a, a, sizeof a);
    for (int t = 0; t < 3; t++) {
      want_s[0] = want_a[12] + 1;
      for (int i = 0; i < N; i++)
        want_a[i] = 2 * (want_a[i] + 1 + want_s[0]);
    }
    store_between(MR1(a, N), MR1(s, 1));
    check("store_between, a", a, want_a, N);
    check("store_between, s", s, want_s, 1);
  }
  return dh_finish(rank, bad);
}
