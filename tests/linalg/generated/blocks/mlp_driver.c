#include "driver_utils.h"
enum { B = 6, D = 8 };
void mlp(MR2_T, MR2_T); // (x, out): torch returns a tensor, bufferization turns
                        // it into a trailing out-param

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (argc < 2) {
    fprintf(stderr, "usage: prog <data-prefix>\n");
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  float *x = dh_read(argv[1], ".x.bin", B * D);
  float *want = dh_read(argv[1], ".expected.bin", B * D);
  float *out = (float *)calloc(B * D, sizeof(float));

  mlp(MR2(x, B, D), MR2(out, B, D));

  int bad = rank == 0 ? dh_compare(out, want, B * D, 1e-4f, 1e-4f) : 0;
  return dh_finish(rank, bad);
}
