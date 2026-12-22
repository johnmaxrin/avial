#include "driver_utils.h"
enum { ROWS = 3, COLS = 4, WIDTH = 8 };
void cols(MR2_T, MR2_T);
void cols_everywhere(MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[ROWS * COLS], m[ROWS * ROWS], twice[ROWS * COLS];
  float out[ROWS * WIDTH], want[ROWS * WIDTH];
  float p[ROWS * COLS], want_p[ROWS * COLS];
  dh_pattern(a, ROWS * COLS, 7, 11);
  dh_pattern(m, ROWS * ROWS, 5, 13);
  for (int i = 0; i < ROWS * COLS; i++)
    twice[i] = a[i] + a[i];
  dh_matmul_ref(m, twice, want_p, ROWS, ROWS, COLS);

  int bad = 0;
  for (int everywhere = 0; everywhere <= 1; everywhere++) {
    // Each rank has values of its own in the columns no task writes, and in the
    // rows it does not get.
    for (int i = 0; i < ROWS * WIDTH; i++)
      out[i] = want[i] = -100.0f - (float)(rank * ROWS * WIDTH + i);
    memset(p, 0, sizeof p);
    for (int r = 0; r < ROWS; r++)
      if (everywhere || rank == 0 || rank == r)
        memcpy(want + r * WIDTH, twice + r * COLS, COLS * sizeof(float));

    if (everywhere)
      cols_everywhere(MR2(a, ROWS, COLS), MR2(m, ROWS, ROWS),
                      MR2(out, ROWS, WIDTH), MR2(p, ROWS, COLS));
    else
      cols(MR2(a, ROWS, COLS), MR2(out, ROWS, WIDTH));
    bad += dh_compare(out, want, ROWS * WIDTH, 0.0f, 0.0f);
    if (everywhere && rank == 0)
      bad += dh_compare(p, want_p, ROWS * COLS, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
