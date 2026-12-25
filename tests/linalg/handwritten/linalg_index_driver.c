#include "driver_utils.h"
enum { R = 5, C = 4, N = R * C };
void linalg_index(MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float in[N], out[N], want[N];
  for (int i = 0; i < R; i++)
    for (int j = 0; j < C; j++) {
      int idx = i * C + j;
      out[idx] = 99.0f; // sentinel: a missing gather leaves it
      in[idx] = (float)(idx % 5) / 4.0f;
      want[idx] = in[idx] + (float)(i * 10 + j);
    }

  linalg_index(MR2(in, R, C), MR2(out, R, C));

  int bad = rank == 0 ? dh_compare(out, want, N, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
