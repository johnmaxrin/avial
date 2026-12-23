// Every rank must get what rank 0 computes from its own values.
#include "driver_utils.h"
#define I0(p) p, p, 0
#define I0_T int32_t *, int32_t *, int64_t
#define I1(p, n) p, p, 0, n, 1
#define I1_T int32_t *, int32_t *, int64_t, int64_t, int64_t
void captured(I1_T, I0_T);
void filled(I1_T, I0_T);
void argument(I1_T, I0_T, I0_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  int32_t s[4], got[4] = {-1, -1, -1, -1}, want[4] = {168, 168, 174, 174};
  for (int i = 0; i < 4; i++)
    s[i] = rank ? -1000 * rank : 42 + i;
  captured(I1(s, 1), I0(&got[0]));
  filled(I1(s, 1), I0(&got[1]));
  argument(I1(s, 4), I0(&got[2]), I0(&got[3]));
  return dh_finish(rank, dh_compare_exact(got, want, sizeof(int32_t), 4));
}
