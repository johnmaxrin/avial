#include "polybench.h"

enum { M = 9, N = 14 };
void kernel_bicg(int32_t, int32_t, PB2_T, PB1_T, PB1_T, PB1_T, PB1_T);

static real A[N][M], s[M], q[N], p[M], r[N];

static void reference(void) {
  for (int i = 0; i < N; i++) {
    q[i] = 0;
    for (int j = 0; j < M; j++) {
      s[j] += r[i] * A[i][j];
      q[i] += A[i][j] * p[j];
    }
  }
}

static void kernel(void) {
  kernel_bicg(M, N, PB2(A), PB1(s), PB1(q), PB1(p), PB1(r));
}

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(s), PB_ARRAY(q), PB_ARRAY(p), PB_ARRAY(r))
