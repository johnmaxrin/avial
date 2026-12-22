#include "driver_utils.h"
enum { N = 5 };
void exchange(MR2_T, MR2_T, MR2_T, MR2_T, float *, float *, int64_t, MR2_T,
              int8_t *, int8_t *, int64_t, int64_t, int64_t, int64_t, int64_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N * N], b[N * N], t[N * N], o[N * N], s[N * N], total;
  float want_t[N * N], want_o[N * N], want_s[N * N], want_total = 0.0f;
  int8_t bytes[N * N], want_bytes[N * N];
  dh_pattern(a, N * N, 7, 11);
  dh_pattern(b, N * N, 5, 13);
  for (int i = 0; i < N * N; i++) {
    want_t[i] = a[i] + b[i];
    want_total += want_t[i];
    want_bytes[i] = want_t[i] > 0.0f;
  }
  for (int i = 0; i < N * N; i++)
    want_s[i] = want_t[i] - want_total;
  dh_matmul_ref(a, want_t, want_o, N, N, N);

  int bad = 0;
  // Twice: the second call must not depend on what the first left behind.
  for (int call = 0; call < 2; call++) {
    for (int i = 0; i < N * N; i++) {
      t[i] = o[i] = s[i] = -100.0f - rank;
      bytes[i] = -1;
    }
    total = -100.0f;
    exchange(MR2(a, N, N), MR2(b, N, N), MR2(t, N, N), MR2(o, N, N), &total,
             &total, 0, MR2(s, N, N), bytes, bytes, 0, N, N, N, 1);
    bad += dh_compare(t, want_t, N * N, 0.0f, 0.0f);
    bad += dh_compare(o, want_o, N * N, 0.0f, 0.0f);
    bad += dh_compare(&total, &want_total, 1, 0.0f, 0.0f);
    bad += dh_compare_exact(bytes, want_bytes, 1, N * N);
    if (rank == 0)
      bad += dh_compare(s, want_s, N * N, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
