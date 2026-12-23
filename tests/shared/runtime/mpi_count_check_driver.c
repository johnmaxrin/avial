#include "driver_utils.h"

void count_check(MR1_T, MR1_T, MR1_T, MR1_T, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  float a[4] = {1, 2, 3, 4}, b[4], short_buf[2], two[2] = {1, 2}, four[4],
        eight[8] = {0};
  count_check(MR1(a, 4), MR1(b, 4), MR1(short_buf, 2), MR1(two, 2),
              MR1(four, 4), MR1(eight, 8));
  // The checks only abort; reaching here with matching lengths is the pass.
  return dh_finish(rank, 0);
}
