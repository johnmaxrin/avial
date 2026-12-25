#include "driver_utils.h"
enum { M1 = 5, K1 = 3, N1 = 4, M2 = 8 };
void matmul_copy_bcast(MR2_T, MR2_T, MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[M1 * K1], b[K1 * N1], t[M1 * N1] = {0}, bc[M1 * N1];
  float x[M2 * M1], out[M2 * N1] = {0}, t_want[M1 * N1] = {0},
                             want[M2 * N1] = {0};
  dh_pattern(a, M1 * K1, 7, 11);
  dh_pattern(b, K1 * N1, 5, 13);
  for (int i = 0; i < M1 * N1; i++)
    bc[i] = 99.0f;
  dh_pattern(x, M2 * M1, 3, 9);

  dh_matmul_ref(a, b, t_want, M1, K1, N1);
  dh_matmul_ref(x, t_want, want, M2, M1, N1);

  matmul_copy_bcast(MR2(a, M1, K1), MR2(b, K1, N1), MR2(t, M1, N1),
                    MR2(bc, M1, N1), MR2(x, M2, M1), MR2(out, M2, N1));

  int bad = dh_compare(bc, t_want, M1 * N1, 0.0f, 0.0f);
  if (rank == 0)
    bad += dh_compare(out, want, M2 * N1, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
