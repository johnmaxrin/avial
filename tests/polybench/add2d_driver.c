#include "polybench.h"

enum { M = 13, N = 9 };
void matadd(int32_t, int32_t, PB2_T, PB2_T, PB2_T);

static real A[M][N], B[M][N], C[M][N];

static void reference(void) {
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      C[i][j] = A[i][j] + B[i][j];
}

static void kernel(void) { matadd(M, N, PB2(A), PB2(B), PB2(C)); }

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(B), PB_ARRAY(C))
