#include "polybench.h"

enum { NI = 13, NJ = 10, NK = 7, NL = 11, NM = 8 };
void kernel_3mm(int32_t, int32_t, int32_t, int32_t, int32_t, PB2_T, PB2_T,
                PB2_T, PB2_T, PB2_T, PB2_T, PB2_T);

static real E[NI][NJ], A[NI][NK], B[NK][NJ], F[NJ][NL], C[NJ][NM], D[NM][NL],
    G[NI][NL];

static void reference(void) {
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NJ; j++) {
      E[i][j] = 0;
      for (int k = 0; k < NK; k++)
        E[i][j] += A[i][k] * B[k][j];
    }
  for (int i = 0; i < NJ; i++)
    for (int j = 0; j < NL; j++) {
      F[i][j] = 0;
      for (int k = 0; k < NM; k++)
        F[i][j] += C[i][k] * D[k][j];
    }
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NL; j++) {
      G[i][j] = 0;
      for (int k = 0; k < NJ; k++)
        G[i][j] += E[i][k] * F[k][j];
    }
}

static void kernel(void) {
  kernel_3mm(NI, NJ, NK, NL, NM, PB2(E), PB2(A), PB2(B), PB2(F), PB2(C), PB2(D),
             PB2(G));
}

PB_MAIN(NULL, PB_ARRAY(E), PB_ARRAY(A), PB_ARRAY(B), PB_ARRAY(F), PB_ARRAY(C),
        PB_ARRAY(D), PB_ARRAY(G))
