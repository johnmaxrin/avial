#include "driver_utils.h"
enum { I = 4, J = 2, K = 3, L = 2048 };
void transposed_weight(MR4_T, MR4_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  static float x[I * J * K * L], out[I * J * K * L], want[I * J * K * L];
  static const float w[K][J] = {{1, 2}, {3, 4}, {5, 6}};
  dh_pattern(x, I * J * K * L, 7, 11);
  for (int i = 0; i < I; i++)
    for (int j = 0; j < J; j++)
      for (int k = 0; k < K; k++)
        for (int l = 0; l < L; l++) {
          int at = ((i * J + j) * K + k) * L + l;
          want[at] = x[at] * w[k][j] + l;
        }

  // Twice: the constant is still right on the second call.
  transposed_weight(MR4(x, I, J, K, L), MR4(out, I, J, K, L));
  memset(out, 0, sizeof out);
  transposed_weight(MR4(x, I, J, K, L), MR4(out, I, J, K, L));

  int bad = rank == 0 ? dh_compare(out, want, I * J * K * L, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
