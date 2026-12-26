#include "driver_utils.h"

#define I32_MR1 int32_t *, int32_t *, int64_t, int64_t, int64_t
typedef void Kernel(I32_MR1, I32_MR1);
extern Kernel mapped_then_loop, loop_then_mapped;

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  Kernel *kernels[] = {mapped_then_loop, loop_then_mapped};
  for (int k = 0; k < 2; ++k) {
    for (int round = 0; round < 2; ++round) {
      int32_t input[5], output[5];
      for (int i = 0; i < 5; ++i) {
        input[i] = 7 * round + i - 3;
        output[i] = -1;
      }
      kernels[k](MR1(input, 5), MR1(output, 5));
      for (int i = 0; i < 5; ++i) {
        int32_t x = 7 * round + i - 3;
        if (input[i] != x || (rank == 0 && output[i] != 4 * x * x)) {
          fprintf(stderr, "rank %d chain %d round %d index %d got %d,%d\n",
                  rank, k, round, i, input[i], output[i]);
          bad = 1;
        }
      }
    }
  }
  return dh_finish(rank, bad);
}
