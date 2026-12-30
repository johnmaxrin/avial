#include "driver_utils.h"

void fused_window(MR1_T, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  float x[18], w[3] = {1, -2, 3}, got[16] = {0}, want[16] = {0};
  for (int i = 0; i < 18; ++i)
    x[i] = i - 7;
  for (int i = 0; i < 16; ++i)
    for (int k = 0; k < 3; ++k) {
      float v = x[i + k] + x[i + k];
      want[i] += v * v * w[k];
    }
  // Only rank zero supplies the inputs. Check the result on both ranks.
  if (rank) {
    for (int i = 0; i < 18; ++i)
      x[i] += 11;
    w[1] = 5;
  }
  fused_window(MR1(x, 18), MR1(w, 3), MR1(got, 16));
  return dh_finish(rank, dh_compare(got, want, 16, 0.0f, 0.0f));
}
