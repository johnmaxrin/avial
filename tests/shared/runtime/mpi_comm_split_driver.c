// Driver for mpi_comm_split.mlir: 4 ranks split by parity, keys in reverse rank
// order, so ranks 0 and 2 become 1 and 0 of the even communicator, and ranks 1
// and 3 become 1 and 0 of the odd one. The allreduce sums the world ranks of
// each half: 0 + 2 and 1 + 3.
#include "driver_utils.h"

#define MR1_I32(p) (p), (p), (int64_t)0, (int64_t)1, (int64_t)1
int32_t split_rank(int32_t color, int32_t key, int32_t *, int32_t *, int64_t,
                   int64_t, int64_t, int32_t *, int32_t *, int64_t, int64_t,
                   int64_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int32_t in = rank, out = -1;
  int32_t newRank = split_rank(rank % 2, -rank, MR1_I32(&in), MR1_I32(&out));
  int32_t wantRank = rank < 2 ? 1 : 0, wantSum = rank % 2 ? 1 + 3 : 0 + 2;
  int bad = size != 4 || newRank != wantRank || out != wantSum;
  if (bad)
    printf("rank %d: split rank %d (want %d), sum %d (want %d)\n", rank,
           newRank, wantRank, out, wantSum);
  return dh_finish(rank, bad);
}
