#include "polybench.h"

enum { N = 14, M = 9 };
void kernel_syr2k(int32_t, int32_t, real, real, PB2_T, PB2_T, PB2_T);

static const real alpha = 1.5, beta = 1.25;
static real C[N][N], A[N][M], B[N][M];

static void reference(void) {
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      C[i][j] *= beta;
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      for (int k = 0; k < M; k++) {
        C[i][j] += alpha * A[i][k] * B[j][k];
        C[i][j] += alpha * B[i][k] * A[j][k];
      }
}

static void kernel(void) {
  kernel_syr2k(M, N, alpha, beta, PB2(C), PB2(A), PB2(B));
}

PB_MAIN(NULL, PB_ARRAY(C), PB_ARRAY(A), PB_ARRAY(B))
