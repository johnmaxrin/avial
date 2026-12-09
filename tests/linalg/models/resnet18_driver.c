#include "driver_utils.h"
enum {
  BATCH = 5,
  C = 3,
  H = 64,
  W = 64,
  CLASSES = 1000,
  N_OUT = BATCH * CLASSES
};
void resnet18(MR4_T, MR2_T); // (input 5x3x64x64, logits 5x1000)

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (argc < 2) {
    fprintf(stderr, "usage: prog <data-prefix>\n");
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  float *x = dh_read(argv[1], ".x.bin", BATCH * C * H * W);
  float *want = dh_read(argv[1], ".expected.bin", N_OUT);
  float *out = (float *)calloc(N_OUT, sizeof(float));

  resnet18(MR4(x, BATCH, C, H, W), MR2(out, BATCH, CLASSES));

  int bad = 0;
  if (rank == 0) {
    // Measured: spread 5.41, min row_diff 0.43, max_abs 3.8e-6.
    bad = dh_compare(out, want, N_OUT, 1e-4f, 1e-4f);
    float min_v = out[0], max_v = out[0];
    for (int i = 0; i < N_OUT; i++) {
      if (out[i] < min_v)
        min_v = out[i];
      if (out[i] > max_v)
        max_v = out[i];
    }
    if (!((max_v - min_v) > 2.0f)) {
      fprintf(stderr, "degenerate output spread: %g\n", max_v - min_v);
      bad++;
    }
    for (int r = 1; r < BATCH; r++) {
      float row_diff = 0.0f;
      for (int c = 0; c < CLASSES; c++) {
        float d = fabsf(out[r * CLASSES + c] - out[c]);
        if (d > row_diff)
          row_diff = d;
      }
      if (!(row_diff > 0.2f)) {
        fprintf(stderr, "row %d not distinct from row 0: %g\n", r, row_diff);
        bad++;
      }
    }
  }
  free(x);
  free(want);
  free(out);
  return dh_finish(rank, bad);
}
