#include "polybench.h"

enum { NI = 13, NJ = 9, NK = 7, NL = 11, M = 10, N = 5 };
void kernel_mixed(real, real, PB2_T, PB2_T, PB2_T, PB2_T, PB2_T, PB2_T, PB2_T,
                  PB2_T, PB2_T, PB2_T, PB2_T);

static const real alpha = 1.5, beta = 1.25;
// gemm: gemmC = gemmA gemmB.
static real gemmA[NI][NL], gemmB[NL][NK], gemmC[NI][NK];
// 2mm: tmp = alpha A B, then D = beta D + tmp C.
static real tmp[NI][NJ], A[NI][NK], B[NK][NJ], C[NJ][NL], D[NI][NL];
// add2d: addC = addA + addB.
static real addA[M][N], addB[M][N], addC[M][N];

static void reference(void) {
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NK; j++) {
      gemmC[i][j] = 0;
      for (int k = 0; k < NL; k++)
        gemmC[i][j] += gemmA[i][k] * gemmB[k][j];
    }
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
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++)
      addC[i][j] = addA[i][j] + addB[i][j];
}

static void kernel(void) {
  kernel_mixed(alpha, beta, PB2(gemmA), PB2(gemmB), PB2(gemmC), PB2(tmp),
               PB2(A), PB2(B), PB2(C), PB2(D), PB2(addA), PB2(addB), PB2(addC));
}

PB_MAIN(NULL, PB_ARRAY(gemmA), PB_ARRAY(gemmB), PB_ARRAY(gemmC), PB_ARRAY(tmp),
        PB_ARRAY(A), PB_ARRAY(B), PB_ARRAY(C), PB_ARRAY(D), PB_ARRAY(addA),
        PB_ARRAY(addB), PB_ARRAY(addC))
