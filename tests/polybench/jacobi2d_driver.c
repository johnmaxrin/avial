#include "polybench.h"

enum { T = 4, M = 14, N = 10 };
void kernel_jacobi_2d(int32_t, int32_t, PB2_T, PB2_T);

static real A[M][N], B[M][N];

static void reference(void) {
  for (int t = 0; t < T; t++) {
    for (int i = 1; i < M - 1; i++)
      for (int j = 1; j < N - 1; j++)
        B[i][j] = (real)(0.2 * (double)(A[i][j] + A[i][j - 1] + A[i][j + 1] +
                                        A[i + 1][j] + A[i - 1][j]));
    for (int i = 1; i < M - 1; i++)
      for (int j = 1; j < N - 1; j++)
        A[i][j] = B[i][j];
  }
}

static void kernel(void) { kernel_jacobi_2d(T, N, PB2(A), PB2(B)); }

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(B))
