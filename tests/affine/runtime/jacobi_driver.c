#include "driver_utils.h"
enum { N = 67, STEPS = 20 }; // the loop bounds in jacobi.mlir
void kernel_jacobi(int32_t, int32_t, MR1_T, MR1_T);

// The kernel's arithmetic: add in f32, scale in f64, round to f32.
static void jacobi_ref(float *a, float *b) {
  for (int t = 0; t < STEPS; t++) {
    for (int i = 1; i < N - 1; i++) {
      float sum = a[i - 1] + a[i];
      sum = sum + a[i + 1];
      b[i] = (float)((double)sum * 0.33333);
    }
    for (int i = 1; i < N - 1; i++)
      a[i] = b[i];
  }
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N], b[N] = {0}, want_a[N], want_b[N] = {0};
  dh_pattern(a, N, 7, 23);
  memcpy(want_a, a, sizeof a);
  jacobi_ref(want_a, want_b);

  kernel_jacobi(STEPS, N, MR1(a, N), MR1(b, N));

  // Every point is computed once, in the same order of operations as the
  // reference, so the result must match exactly. Rank 0 holds the full result.
  int bad = rank == 0 ? dh_compare(a, want_a, N, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
