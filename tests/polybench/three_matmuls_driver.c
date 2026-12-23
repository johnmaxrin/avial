#include "polybench.h"

enum { NI = 13, NJ = 7, NK = 11 };
void matmul(int32_t, int32_t, int32_t, PB2_T, PB2_T, PB2_T, PB2_T, PB2_T, PB2_T,
            PB2_T, PB2_T, PB2_T);

static void multiply(real A[NI][NK], real B[NK][NJ], real C[NI][NJ]) {
  for (int i = 0; i < NI; i++)
    for (int j = 0; j < NJ; j++) {
      C[i][j] = 0;
      for (int k = 0; k < NK; k++)
        C[i][j] += A[i][k] * B[k][j];
    }
}

static real A[NI][NK], B[NK][NJ], C[NI][NJ], D[NI][NK], E[NK][NJ], F[NI][NJ],
    G[NI][NK], H[NK][NJ], I[NI][NJ];

static void reference(void) {
  multiply(A, B, C);
  multiply(D, E, F);
  multiply(G, H, I);
}

static void kernel(void) {
  matmul(NI, NJ, NK, PB2(A), PB2(B), PB2(C), PB2(D), PB2(E), PB2(F), PB2(G),
         PB2(H), PB2(I));
}

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(B), PB_ARRAY(C), PB_ARRAY(D), PB_ARRAY(E),
        PB_ARRAY(F), PB_ARRAY(G), PB_ARRAY(H), PB_ARRAY(I))
