#include "polybench.h"

enum { N = 14 };
void kernel_gemver(int32_t, real, real, PB2_T, PB1_T, PB1_T, PB1_T, PB1_T,
                   PB1_T, PB1_T, PB1_T, PB1_T);

static const real alpha = 1.5, beta = 1.25;
static real A[N][N], u1[N], v1[N], u2[N], v2[N], w[N], x[N], y[N], z[N];

static void reference(void) {
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      A[i][j] = A[i][j] + u1[i] * v1[j] + u2[i] * v2[j];
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      x[i] += beta * A[j][i] * y[j];
  for (int i = 0; i < N; i++)
    x[i] += z[i];
  for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
      w[i] += alpha * A[i][j] * x[j];
}

static void kernel(void) {
  kernel_gemver(N, alpha, beta, PB2(A), PB1(u1), PB1(v1), PB1(u2), PB1(v2),
                PB1(w), PB1(x), PB1(y), PB1(z));
}

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(u1), PB_ARRAY(v1), PB_ARRAY(u2),
        PB_ARRAY(v2), PB_ARRAY(w), PB_ARRAY(x), PB_ARRAY(y), PB_ARRAY(z))
