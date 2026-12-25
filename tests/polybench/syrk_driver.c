#define PB_REAL double
#include "polybench.h"

enum { N = 14, M = 9 };
void kernel_syrk(int32_t, int32_t, real, real, PB2_T, PB2_T);

static const real alpha = 1.5, beta = 1.25;
static real C[N][16], A[N][M];

static void reference(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j <= i; j++)
      C[i][j] *= beta;
    for (int k = 0; k < M; k++)
      for (int j = 0; j <= i; j++)
        C[i][j] += alpha * A[i][k] * A[j][k];
  }
}

static void kernel(void) { kernel_syrk(N, M, alpha, beta, PB2(C), PB2(A)); }

PB_MAIN(NULL, PB_ARRAY(C), PB_ARRAY(A))
