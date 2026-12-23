#include "polybench.h"

enum { NI = 13, NJ = 7, NK = 11 };
void matmul(int32_t, int32_t, int32_t, PB2_T, PB2_T, PB2_T);

static real A[NI][NK], B[NK][NJ], C[NI][NJ];

static void reference(void) {
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NJ; j++) {
      C[i][j] = 0;
      for (int k = 0; k < NK; k++)
        C[i][j] += A[i][k] * B[k][j];
    }
}

static void kernel(void) { matmul(NI, NJ, NK, PB2(A), PB2(B), PB2(C)); }

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(B), PB_ARRAY(C))
