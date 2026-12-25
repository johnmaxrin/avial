#include "polybench.h"

enum { N = 14 };
void kernel_trmm(int32_t, real, PB2_T, PB2_T);

static const real alpha = 0.25;
static real A[N][N], B[N][N];

static void reference(void) {
  for (int i = 1; i < N; i++)
    for (int j = 0; j < N; j++)
      for (int k = 0; k < i; k++)
        B[i][j] += alpha * A[i][k] * B[j][k];
}

static void kernel(void) { kernel_trmm(N, alpha, PB2(A), PB2(B)); }

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(B))
