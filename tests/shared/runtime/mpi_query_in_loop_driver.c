// Driver for mpi_query_in_loop.mlir: each of 3 million iterations adds the
// rank and the size.
#include "driver_utils.h"

int32_t sum_queries(int64_t n);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const int64_t n = 3000000;
  int32_t got = sum_queries(n), want = (int32_t)(n * (rank + size));
  int bad = got != want;
  if (bad)
    printf("rank %d: sum %d, want %d\n", rank, got, want);
  return dh_finish(rank, bad);
}
