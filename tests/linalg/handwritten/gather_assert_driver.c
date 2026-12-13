#include "driver_utils.h"
enum { N = 6, D = 4 };
// (ids: memref<6xi64>, out: memref<6x4xf32>)
void gather_assert(int64_t *, int64_t *, int64_t, int64_t, int64_t, MR2_T);

// prog [out-of-range]: with the argument, one id is past the table, and the
// bounds check must abort.
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int64_t ids[N] = {3, 0, 6, 2, 5, 1};
  if (argc > 1 && strcmp(argv[1], "out-of-range") == 0)
    ids[4] = 7;
  float out[N * D], want[N * D];
  for (int i = 0; i < N; i++)
    for (int j = 0; j < D; j++) {
      out[i * D + j] = 99.0f; // sentinel: a missing gather leaves it
      want[i * D + j] = (float)(ids[i] * 10 + j);
    }

  gather_assert(ids, ids, 0, N, 1, MR2(out, N, D));

  int bad = rank == 0 ? dh_compare(out, want, N * D, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
