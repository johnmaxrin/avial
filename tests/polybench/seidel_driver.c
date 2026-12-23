#include "polybench.h"

enum { T = 3, M = 14, N = 10 };
void kernel_seidel_2d(int32_t, int32_t, PB2_T);

static real A[M][N];

static void reference(void) {
  for (int t = 0; t < T; t++)
    for (int i = 1; i < M - 1; i++)
      for (int j = 1; j < N - 1; j++)
        A[i][j] =
            (real)((double)(A[i - 1][j - 1] + A[i - 1][j] + A[i - 1][j + 1] +
                            A[i][j - 1] + A[i][j] + A[i][j + 1] +
                            A[i + 1][j - 1] + A[i + 1][j] + A[i + 1][j + 1]) /
                   9.0);
}

static void kernel(void) { kernel_seidel_2d(T, N, PB2(A)); }

PB_MAIN(NULL, PB_ARRAY(A))
