#include "driver_utils.h"
enum { M = 19, N = 5, SIZE = M * N }; // the sizes in halo_exchange.mlir
void time_steps(MR2_T, MR2_T, int64_t);
void wide_halo(MR2_T, MR2_T);
void other_bounds(MR2_T, MR2_T, MR2_T);
void two_writers(MR2_T, MR2_T);
void private_buffer(MR2_T, MR2_T);
void stencil_after(MR2_T, MR2_T, MR2_T);
void two_outputs(MR2_T, MR2_T, MR2_T, MR2_T);

typedef float Buffer[M][N];

static void stencil(Buffer src, Buffer dst, int lo, int hi, int below,
                    int above) {
  for (int i = lo; i < hi; i++)
    for (int j = 0; j < N; j++) {
      float sum = src[i - below][j] + src[i][j];
      sum = sum + src[i + above][j];
      dst[i][j] = sum * 0.25f;
    }
}

static void scale(Buffer src, Buffer dst, int lo, int hi, int firstColumn,
                  int endColumn, float factor) {
  for (int i = lo; i < hi; i++)
    for (int j = firstColumn; j < endColumn; j++)
      dst[i][j] = src[i][j] * factor;
}

static void timeSteps(Buffer a, Buffer b, int steps, int lo, int hi, int below,
                      int above) {
  for (int t = 0; t < steps; t++) {
    stencil(a, b, lo, hi, below, above);
    scale(b, a, lo, hi, 0, N, 1);
  }
}

static Buffer a, b, d, e, wantA, wantB, wantD, wantE;

static void reset(void) {
  dh_pattern(&a[0][0], SIZE, 7, 23);
  dh_pattern(&b[0][0], SIZE, 5, 19);
  dh_pattern(&d[0][0], SIZE, 3, 17);
  dh_pattern(&e[0][0], SIZE, 11, 13);
  memcpy(wantA, a, sizeof a);
  memcpy(wantB, b, sizeof b);
  memcpy(wantD, d, sizeof d);
  memcpy(wantE, e, sizeof e);
}

// Each element is computed by the same operations as here, so the results must
// match exactly. Rank 0 has all of them.
static int check(int rank, const char *kernel) {
  if (rank != 0)
    return 0;
  int bad = dh_compare(&a[0][0], &wantA[0][0], SIZE, 0, 0) +
            dh_compare(&b[0][0], &wantB[0][0], SIZE, 0, 0) +
            dh_compare(&d[0][0], &wantD[0][0], SIZE, 0, 0) +
            dh_compare(&e[0][0], &wantE[0][0], SIZE, 0, 0);
  if (bad)
    printf("%s: wrong results\n", kernel);
  return bad;
}

#define BUFFER(x) MR2(&x[0][0], M, N)

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  for (int steps = 0; steps < 8; steps += 7) {
    reset();
    timeSteps(wantA, wantB, steps, 1, M - 1, 1, 1);
    if (steps == 0 && rank != 0)
      memset(a, 0, sizeof a);
    time_steps(BUFFER(a), BUFFER(b), steps);
    bad += check(rank, "time_steps");
  }

  reset();
  timeSteps(wantA, wantB, 4, 7, 17, 7, 2);
  wide_halo(BUFFER(a), BUFFER(b));
  bad += check(rank, "wide_halo");

  reset();
  scale(wantD, wantA, 0, M, 0, N, 2);
  timeSteps(wantA, wantB, 3, 1, M - 1, 1, 1);
  scale(wantA, wantD, 0, M, 0, N, 2);
  other_bounds(BUFFER(a), BUFFER(b), BUFFER(d));
  bad += check(rank, "other_bounds");

  reset();
  for (int t = 0; t < 3; t++) {
    timeSteps(wantA, wantB, 1, 1, M - 1, 1, 1);
    scale(wantB, wantA, 4, 11, 1, 3, 1);
  }
  two_writers(BUFFER(a), BUFFER(b));
  bad += check(rank, "two_writers");

  reset();
  static Buffer tmp;
  scale(wantA, tmp, 0, M, 0, N, 2);
  stencil(tmp, wantB, 2, 17, 2, 1);
  private_buffer(BUFFER(a), BUFFER(b));
  bad += check(rank, "private_buffer");

  reset();
  timeSteps(wantA, wantB, 3, 1, M - 1, 1, 1);
  stencil(wantA, wantD, 1, M - 1, 1, 1);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      wantD[i][j] = wantB[9][j] + wantD[i][j];
  stencil_after(BUFFER(a), BUFFER(b), BUFFER(d));
  bad += check(rank, "stencil_after");

  reset();
  scale(wantA, wantB, 0, M, 0, N, 2);
  scale(wantA, wantD, 0, M, 0, N, 0.25f);
  for (int i = 1; i < M - 1; i++)
    for (int j = 0; j < N; j++) {
      float sum = wantB[i - 1][j] + wantB[i + 1][j];
      wantE[i][j] = sum + wantD[M - 1 - i][j];
    }
  two_outputs(BUFFER(a), BUFFER(b), BUFFER(d), BUFFER(e));
  bad += check(rank, "two_outputs");

  return dh_finish(rank, bad);
}
