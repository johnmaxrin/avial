#include "driver_utils.h"
enum { N = 13 }; // the size of the buffers in replicate_from_input.mlir
void missing_ids(MR1_T, MR1_T, MR1_T);
void unwritten_output(MR1_T, MR1_T, MR1_T);
void size_in_body(MR1_T, MR1_T);

static int rank, bad;

// Rank 0 holds the full result.
static void check(const char *name, const float *got, const float *want,
                  int n) {
  if (rank != 0 || dh_compare(got, want, n, 0.0f, 0.0f) == 0)
    return;
  fprintf(stderr, "%s is wrong\n", name);
  bad = 1;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N];
  dh_pattern(a, N, 7, 23);
  {
    float b[N] = {0}, c[N] = {0}, want[N];
    for (int i = 0; i < N; i++)
      want[i] = a[12 - i];
    missing_ids(MR1(a, N), MR1(b, N), MR1(c, N));
    check("missing_ids", c, want, N);
  }
  {
    float b[N] = {0}, c[N] = {0}, want[N] = {0};
    memcpy(want, a, 4 * sizeof *a);
    unwritten_output(MR1(a, N), MR1(b, N), MR1(c, N));
    check("unwritten_output, b", b, a, N);
    check("unwritten_output, c", c, want, N);
  }
  {
    float b[N] = {0}, want[N];
    for (int i = 0; i < N; i++)
      want[i] = a[i] + N;
    size_in_body(MR1(a, N), MR1(b, N));
    check("size_in_body", b, want, N);
  }
  return dh_finish(rank, bad);
}
