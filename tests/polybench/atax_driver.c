#include "polybench.h"

enum { M = 14, N = 9 };
void kernel_atax(int32_t, int32_t, PB2_T, PB1_T, PB1_T, PB1_T);

static real A[M][N], x[N], y[N], tmp[M];

static void reference(void) {
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++)
      tmp[i] += A[i][j] * x[j];
    for (int j = 0; j < N; j++)
      y[j] += A[i][j] * tmp[i];
  }
}

static void kernel(void) {
  kernel_atax(M, N, PB2(A), PB1(x), PB1(y), PB1(tmp));
}

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(x), PB_ARRAY(y), PB_ARRAY(tmp))
