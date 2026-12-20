#include "driver_utils.h"
enum { N = 8 };
void pointer_write(MR1_T, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N], o[N], res[N], want_o[N], want_res[N];
  for (int i = 0; i < N; i++) {
    a[i] = want_o[i] = (float)(i + 1);
    want_res[i] = 2 * a[i];
    o[i] = res[i] = -1;
  }
  pointer_write(MR1(a, N), MR1(o, N), MR1(res, N));
  // The copy runs on every rank; %o is gathered to rank 0.
  bad += dh_compare(res, want_res, N, 0, 0);
  if (rank == 0)
    bad += dh_compare(o, want_o, N, 0, 0);
  return dh_finish(rank, bad);
}
