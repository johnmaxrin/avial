#include "driver_utils.h"
enum { R = 5, C = 4, N = R * C };
void math_exp(MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float in[N], out[N], want[N];
  for (int i = 0; i < N; i++) {
    out[i] = 99.0f; // sentinel: a missing gather leaves it
    in[i] = (float)(i % 9 - 4) * 0.5f;
    want[i] = expf(in[i]);
  }

  math_exp(MR2(in, R, C), MR2(out, R, C));

  int bad = rank == 0 ? dh_compare(out, want, N, 1e-5f, 1e-6f) : 0;
  return dh_finish(rank, bad);
}
