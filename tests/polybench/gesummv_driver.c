#include "polybench.h"

enum { M = 14, N = 9 };
void kernel_gesummv(int32_t, real, real, PB2_T, PB2_T, PB1_T, PB1_T, PB1_T);

static const real alpha = 1.5, beta = 1.25;
static real A[M][N], B[M][N], tmp[M], x[N], y[M];

static void reference(void) {
  for (int i = 0; i < M; i++) {
    tmp[i] = 0;
    y[i] = 0;
    for (int j = 0; j < N; j++) {
      tmp[i] += A[i][j] * x[j];
      y[i] += B[i][j] * x[j];
    }
    y[i] = alpha * tmp[i] + beta * y[i];
  }
}

static void kernel(void) {
  kernel_gesummv(M, alpha, beta, PB2(A), PB2(B), PB1(tmp), PB1(x), PB1(y));
}

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(B), PB_ARRAY(tmp), PB_ARRAY(x), PB_ARRAY(y))
