#include "polybench.h"

enum { M = 14, N = 9 };
void kernel_mvt(int32_t, PB1_T, PB1_T, PB1_T, PB1_T, PB2_T);

static real x_1[M], x_2[N], y_1[N], y_2[M], A[M][N];

static void reference(void) {
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      x_1[i] += A[i][j] * y_1[j];
  for (int i = 0; i < N; i++)
    for (int j = 0; j < M; j++)
      x_2[i] += A[j][i] * y_2[j];
}

static void kernel(void) {
  kernel_mvt(N, PB1(x_1), PB1(x_2), PB1(y_1), PB1(y_2), PB2(A));
}

PB_MAIN(NULL, PB_ARRAY(x_1), PB_ARRAY(x_2), PB_ARRAY(y_1), PB_ARRAY(y_2),
        PB_ARRAY(A))
