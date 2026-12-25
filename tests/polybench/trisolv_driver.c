#include "polybench.h"

enum { N = 14 };
void kernel_trisolv(int32_t, PB2_T, PB1_T, PB1_T);

static real L[N][N], x[N], b[N];

static void reference(void) {
  for (int i = 0; i < N; i++) {
    x[i] = b[i];
    for (int j = 0; j < i; j++)
      x[i] -= L[i][j] * x[j];
    x[i] /= L[i][i];
  }
}

static void kernel(void) { kernel_trisolv(N, PB2(L), PB1(x), PB1(b)); }

PB_MAIN(NULL, PB_ARRAY(L), PB_ARRAY(x), PB_ARRAY(b))
