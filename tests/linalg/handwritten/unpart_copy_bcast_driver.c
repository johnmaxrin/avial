#include "driver_utils.h"
enum { R = 4, C = 4, N = R * C };
void unpart_copy_bcast(MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float in[N], t[N], b[N], out[N], b_want[N], want[N];
  for (int i = 0; i < N; i++) {
    in[i] = (float)((i * 7) % 11 - 5) / 4.0f;
    t[i] = 99.0f;
    b[i] = 99.0f;
    out[i] = 99.0f;
  }
  for (int i = 0; i < R; i++)
    for (int j = 0; j < C; j++) {
      b_want[j * R + i] = in[i * C + j];
      want[j * R + i] = 2.0f * b_want[j * R + i];
    }

  unpart_copy_bcast(MR2(in, R, C), MR2(t, R, C), MR2(b, R, C), MR2(out, R, C));

  int bad = dh_compare(b, b_want, N, 0.0f, 0.0f);
  if (rank == 0)
    bad += dh_compare(out, want, N, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
