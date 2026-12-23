#include "polybench.h"

enum { NR = 7, NQ = 4, NS = 5, Q = 6, P = 8 };
// The arrays have Q x P elements in each r, of which the kernel sums NQ x NS
// and copies NQ x P.
void kernel_doitgen(int32_t, int32_t, int32_t, PB3_T, PB2_T, PB3_T);

static real A[NR][Q][P], C4[NS][P], sum[NR][Q][P];

static void reference(void) {
  for (int r = 0; r < NR; r++)
    for (int q = 0; q < NQ; q++) {
      for (int p = 0; p < NS; p++) {
        sum[r][q][p] = 0;
        for (int s = 0; s < NS; s++)
          sum[r][q][p] += A[r][q][s] * C4[s][p];
      }
      for (int p = 0; p < P; p++)
        A[r][q][p] = sum[r][q][p];
    }
}

static void kernel(void) {
  kernel_doitgen(NR, NQ, NS, PB3(A), PB2(C4), PB3(sum));
}

PB_MAIN(NULL, PB_ARRAY(A), PB_ARRAY(C4), PB_ARRAY(sum))
