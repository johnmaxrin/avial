#include "driver_utils.h"
enum { R = 4, C = 8 };
void bcast_half_rows(MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // Each rank starts with its own values outside the two half rows, which
  // must stay as they are.
  float out[R * C], want[R * C];
  for (int i = 0; i < R * C; i++)
    out[i] = want[i] = -1.0f - (float)rank;
  for (int j = 0; j < C / 2; j++) {
    want[0 * C + j] = 1.0f;
    want[1 * C + j] = 2.0f;
  }

  bcast_half_rows(MR2(out, R, C));

  int bad = dh_compare(out, want, R * C, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
