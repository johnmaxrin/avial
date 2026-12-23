#include "polybench.h"

enum { T = 5, N = 31 };
void kernel_jacobi(int32_t, int32_t, PB1_T, PB1_T);

static real A[N], B[N];

static void reference(void) {
  for (int t = 0; t < T; t++) {
    for (int i = 1; i < N - 1; i++)
      B[i] = (real)(0.33333 * (double)(A[i - 1] + A[i] + A[i + 1]));
    for (int i = 1; i < N - 1; i++)
      A[i] = B[i];
  }
}

static void kernel(void) { kernel_jacobi(T, N, PB1(A), PB1(B)); }

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(B))
