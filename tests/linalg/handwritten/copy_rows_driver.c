#include "driver_utils.h"
enum { M = 6, N = 8, K = 3 };
void blur_rows(MR2_T, MR1_T, MR2_T);
void blur_columns(MR2_T, MR1_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float in[M * N], w[K] = {1.0f, 2.0f, 4.0f};
  float rows[M * N], columns[M * N], wantRows[M * N], wantColumns[M * N];
  dh_pattern(in, M * N, 7, 11);
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      float alongRow = 0, alongColumn = 0;
      for (int k = 0; k < K; k++) {
        int r = i + k - 1, c = j + k - 1;
        if (c >= 0 && c < N)
          alongRow += 2 * in[i * N + c] * w[k];
        if (r >= 0 && r < M)
          alongColumn += 2 * in[r * N + j] * w[k];
      }
      wantRows[i * N + j] = alongRow;
      wantColumns[i * N + j] = alongColumn;
    }

  blur_rows(MR2(in, M, N), MR1(w, K), MR2(rows, M, N));
  blur_columns(MR2(in, M, N), MR1(w, K), MR2(columns, M, N));

  int bad = 0;
  if (rank == 0)
    bad = dh_compare(rows, wantRows, M * N, 0.0f, 0.0f) +
          dh_compare(columns, wantColumns, M * N, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
