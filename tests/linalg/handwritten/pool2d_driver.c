#include "driver_utils.h"
#include <float.h>
enum { N = 5, C = 4, IH = 8, IW = 8, KH = 3, KW = 3, OH = 3, OW = 3 };
void pool2d(MR4_T, MR2_T, MR4_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  static float in[N * C * IH * IW];
  static float window[KH * KW] = {0};
  static float out[N * C * OH * OW] = {0}, want[N * C * OH * OW] = {0};
  for (int n = 0; n < N; n++)
    for (int i = 0; i < C * IH * IW; i++) {
      int idx = n * C * IH * IW + i;
      in[idx] = (n == 0) ? -(float)(i % 7 + 1) / 4.0f
                         : (float)((idx * 7) % 11 - 5) / 4.0f;
    }

  int has_neg = 0;
  for (int n = 0; n < N; n++)
    for (int c = 0; c < C; c++)
      for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
          float m = -FLT_MAX;
          for (int kh = 0; kh < KH; kh++)
            for (int kw = 0; kw < KW; kw++) {
              float v =
                  in[((n * C + c) * IH + (2 * oh + kh)) * IW + (2 * ow + kw)];
              if (v > m)
                m = v;
            }
          if (m < 0.0f)
            has_neg = 1;
          want[((n * C + c) * OH + oh) * OW + ow] = m;
        }
  if (!has_neg) {
    fprintf(stderr, "pool2d_driver: expected negative reference window\n");
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  pool2d(MR4(in, N, C, IH, IW), MR2(window, KH, KW), MR4(out, N, C, OH, OW));

  int bad = rank == 0 ? dh_compare(out, want, N * C * OH * OW, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
