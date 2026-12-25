#include "polybench.h"

enum { N = 14 };
void kernel_floyd_warshall(int32_t, PB2_T);

static real path[N][N];

static void reference(void) {
  for (int k = 0; k < N; k++)
    for (int i = 0; i < N; i++)
      for (int j = 0; j < N; j++) {
        real through = path[i][k] + path[k][j];
        path[i][j] = path[i][j] < through ? path[i][j] : through;
      }
}

static void kernel(void) { kernel_floyd_warshall(N, PB2(path)); }

PB_MAIN(NULL, PB_ARRAY(path))
