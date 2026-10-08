#include "driver_utils.h"
void resnet18(MR4_T, MR2_T);  // (input 1x3x64x64, logits 1x1000)

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (argc < 2) { fprintf(stderr, "usage: prog <data-prefix>\n"); MPI_Abort(MPI_COMM_WORLD, 2); }

  float *x = dh_read(argv[1], ".x.bin", 1 * 3 * 64 * 64);
  float *want = dh_read(argv[1], ".expected.bin", 1000);
  float *out = (float *)calloc(1000, sizeof(float));

  resnet18(MR4(x, 1, 3, 64, 64), MR2(out, 1, 1000));

  // looser tolerance: reduction order differs from torch over ~20 layers
  int bad = rank == 0 ? dh_compare(out, want, 1000, 1e-3f, 1e-3f) : 0;
  return dh_finish(rank, bad);
}
