#include "driver_utils.h"
enum { M = 8, N = 4 };
void schedule_alloca(MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[M * N], b[M * N], out[M * N] = {0}, out2[M * N] = {0};
  float want[M * N], want2[M * N];
  dh_pattern(a, M * N, 7, 11);
  dh_pattern(b, M * N, 5, 13);
  for (int i = 0; i < M * N; i++) {
    want2[i] = a[i] + b[i];
    want[i] = want2[i] * a[i];
  }

  schedule_alloca(MR2(a, M, N), MR2(b, M, N), MR2(out, M, N), MR2(out2, M, N));

  int bad = 0;
  if (rank == 0) {
    bad += dh_compare(out, want, M * N, 0.0f, 0.0f);
    bad += dh_compare(out2, want2, M * N, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
