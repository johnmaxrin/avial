#include "driver_utils.h"
#define I32_MR1 int32_t *, int32_t *, int64_t, int64_t, int64_t
extern void mixed_checkpoint(I32_MR1, I32_MR1, I32_MR1, I32_MR1);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int32_t a[8], b[8] = {0}, c[8] = {0}, s[1] = {0};
  // Each route must seed in-place updates from node zero. Serial
  // increments stay local even when a task captures their result.
  s[0] = rank;
  for (int i = 0; i < 8; ++i) {
    a[i] = 10 * i + rank;
    b[i] = c[i] = rank;
  }
  mixed_checkpoint(MR1(a, 8), MR1(b, 8), MR1(c, 8), MR1(s, 1));
  if (s[0] != rank + 2) {
    fprintf(stderr, "rank %d counted %d serial updates\n", rank, s[0]);
    bad = 1;
  }
  if (rank == 0) {
    for (int i = 0; i < 8; ++i) {
      if (a[i] != 10 * i + 1 || b[i] != 10 * (7 - i) + 2 ||
          c[i] != 10 * i + 4) {
        fprintf(stderr, "mixed checkpoint at %d got %d,%d,%d\n", i, a[i], b[i],
                c[i]);
        bad = 1;
      }
    }
  }
  return dh_finish(rank, bad);
}
