// Every rank must have all of x + x in out (see global_loop_store.mlir).
#include "driver_utils.h"
enum { N = 8 };
void global_loop_store(MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float x[N], out[N], want[N];
  for (int i = 0; i < N; i++) {
    x[i] = (float)(i + 1);
    out[i] = 99.0f;
    want[i] = 2.0f * x[i];
  }
  global_loop_store(MR1(x, N), MR1(out, N));
  return dh_finish(rank, dh_compare(out, want, N, 0.0f, 0.0f));
}
