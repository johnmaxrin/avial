#include "polybench.h"

enum { M = 12, N = 9 };
void kernel_symm(int32_t, int32_t, real, real, PB2_T, PB2_T, PB2_T);

static const real alpha = 1.5, beta = 1.25;
static real C[M][N], A[M][M], B[M][N];

static void reference(void) {
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      real sum = 0;
      for (int k = 0; k < j - 1; k++) {
        C[k][j] += alpha * A[k][i] * B[i][j];
        sum += B[k][j] * A[k][i];
      }
      C[i][j] = beta * C[i][j] + alpha * A[i][i] * B[i][j] + alpha * sum;
    }
}

static void kernel(void) {
  kernel_symm(M, N, alpha, beta, PB2(C), PB2(A), PB2(B));
}

PB_MAIN(NULL, PB_ARRAY(C), PB_ARRAY(A), PB_ARRAY(B))
