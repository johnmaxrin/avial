#include "driver_utils.h"
enum { N = 13 }; // the size of the buffers in linalg_beside_time_loop.mlir
void linalg_beside_time_loop(MR1_T, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N], b[N], c[N], want_b[N], want_c[N];
  dh_pattern(a, N, 7, 23);
  dh_pattern(b, N, 5, 31);
  dh_pattern(c, N, 11, 29);

  for (int i = 0; i < N; i++)
    want_b[i] = 2 * a[i];
  for (int t = 0; t < 3; t++) {
    for (int i = 0; i < N; i++)
      want_c[i] = want_b[N - 1 - i] + a[i];
    memcpy(want_b, want_c, sizeof want_b);
  }
  for (int i = 0; i < N; i++)
    want_c[i] *= want_b[N - 1 - i];

  linalg_beside_time_loop(MR1(a, N), MR1(b, N), MR1(c, N));
  // Node 0 has the results.
  int bad = rank == 0 && (dh_compare(b, want_b, N, 0.0f, 0.0f) != 0 ||
                          dh_compare(c, want_c, N, 0.0f, 0.0f) != 0);
  // Exact alias forces the whole sequence, including the linalg producer
  // and consumer, to execute in source order on every rank.
  float ref[N];
  for (int i = 0; i < N; ++i)
    ref[i] = a[i] * 2;
  for (int t = 0; t < 3; ++t) {
    for (int i = 0; i < N; ++i)
      want_c[i] = ref[N - 1 - i] + ref[i];
    memcpy(ref, want_c, sizeof ref);
  }
  for (int i = 0; i < N; ++i)
    want_c[i] *= ref[N - 1 - i];
  linalg_beside_time_loop(MR1(a, N), MR1(a, N), MR1(c, N));
  bad |= dh_compare(a, ref, N, 0, 0) || dh_compare(c, want_c, N, 0, 0);
  return dh_finish(rank, bad);
}
