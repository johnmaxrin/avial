#include "driver_utils.h"
enum { N = 4 };
void task_block_args(MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float in[N], out[N] = {0}, want[N];
  dh_pattern(in, N, 7, 11);
  for (int i = 0; i < N; i++)
    want[i] = 2.0f * in[i];

  // Only logical node zero has the input. A task-only delivery must
  // leave the caller's local copy untouched, including on node one.
  float local[N];
  for (int i = 0; i < N; ++i) {
    in[i] += 100 * rank;
    local[i] = in[i];
  }
  task_block_args(MR1(in, N), MR1(out, N));

  int bad = dh_compare(in, local, N, 0.0f, 0.0f);
  if (rank == 0)
    bad += dh_compare(out, want, N, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
