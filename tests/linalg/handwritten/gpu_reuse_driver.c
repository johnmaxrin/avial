#include "driver_utils.h"

enum { M = 5, N = 4 };
void elementwise(MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int bad = 0;
  for (int call = 0; call < 2; ++call) {
    float a[M * N], b[M * N], out[M * N], want[M * N];
    for (int i = 0; i < M * N; ++i) {
      a[i] = i + 3 * call + 100 * rank;
      b[i] = 2 * i - 7 - call - 50 * rank;
      want[i] = (a[i] + b[i]) * b[i];
      out[i] = -1234.0f;
    }
    elementwise(MR2(a, M, N), MR2(b, M, N), MR2(out, M, N));
    if (rank == 0)
      bad += dh_compare(out, want, M * N, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
