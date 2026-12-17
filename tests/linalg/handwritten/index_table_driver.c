#include "driver_utils.h"
enum { N = 8 };
void index_table(int64_t *, int64_t *, int64_t, int64_t, int64_t, int64_t *,
                 int64_t *, int64_t, int64_t, int64_t, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int64_t a[N], idx[N];
  float t[N], o[N], want[N];
  for (int i = 0; i < N; i++) {
    a[i] = i;
    idx[i] = (int64_t)1 << 40; // using one as an index faults
    t[i] = (float)(i + 1);
    o[i] = 99.0f;
    want[i] = (float)(i + 1); // idx[7 - i] = i
  }

  index_table(MR1(a, N), MR1(idx, N), MR1(t, N), MR1(o, N));

  int bad = 0;
  if (rank == 0)
    bad += dh_compare(o, want, N, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
