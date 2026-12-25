#include "polybench.h"

enum { NI = 13, NJ = 9, NK = 7, NL = 11 };
void kernel_2mm(int32_t, int32_t, int32_t, int32_t, real, real, PB2_T, PB2_T,
                PB2_T, PB2_T, PB2_T);

static const real alpha = 1.5, beta = 1.25;
static real tmp[NI][NJ], A[NI][NK], B[NK][NJ], C[NJ][NL], D[NI][NL];

static void reference(void) {
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NJ; j++) {
      tmp[i][j] = 0;
      for (int k = 0; k < NK; k++)
        tmp[i][j] += alpha * A[i][k] * B[k][j];
    }
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NL; j++) {
      D[i][j] *= beta;
      for (int k = 0; k < NJ; k++)
        D[i][j] += tmp[i][k] * C[k][j];
    }
}

static void kernel(void) {
  kernel_2mm(NI, NJ, NK, NL, alpha, beta, PB2(tmp), PB2(A), PB2(B), PB2(C),
             PB2(D));
}

PB_MAIN(NULL, PB_ARRAY(tmp), PB_ARRAY(A), PB_ARRAY(B), PB_ARRAY(C), PB_ARRAY(D))
