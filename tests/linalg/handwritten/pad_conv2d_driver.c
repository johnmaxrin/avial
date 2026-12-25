#include "driver_utils.h"
enum {
  N = 5,
  IC = 3,
  OC = 4,
  IH = 8,
  IW = 8,
  PH = 10,
  PW = 10,
  KH = 3,
  KW = 3,
  OH = 8,
  OW = 8
};
void pad_conv2d(MR4_T, MR4_T, MR4_T, MR4_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  static float in[N * IC * IH * IW], w[OC * IC * KH * KW];
  static float pad[N * IC * PH * PW],
      out[N * OC * OH * OW] = {0}, want[N * OC * OH * OW] = {0};
  dh_pattern(in, N * IC * IH * IW, 7, 11);
  dh_pattern(w, OC * IC * KH * KW, 5, 13);
  // Pre-seed pad with non-zero sentinel so skipped/misordered zero-fill fails
  // immediately.
  for (int i = 0; i < N * IC * PH * PW; i++)
    pad[i] = 99.0f;

  for (int n = 0; n < N; n++)
    for (int oc = 0; oc < OC; oc++)
      for (int oh = 0; oh < OH; oh++)
        for (int ow = 0; ow < OW; ow++) {
          float acc = 0;
          for (int ic = 0; ic < IC; ic++)
            for (int kh = 0; kh < KH; kh++)
              for (int kw = 0; kw < KW; kw++) {
                int ih = oh + kh - 1, iw = ow + kw - 1;
                float iv = (ih >= 0 && ih < IH && iw >= 0 && iw < IW)
                               ? in[((n * IC + ic) * IH + ih) * IW + iw]
                               : 0.0f;
                acc += iv * w[oc * IC * KH * KW + ic * KH * KW + kh * KW + kw];
              }
          want[((n * OC + oc) * OH + oh) * OW + ow] = acc;
        }

  pad_conv2d(MR4(in, N, IC, IH, IW), MR4(pad, N, IC, PH, PW),
             MR4(w, OC, IC, KH, KW), MR4(out, N, OC, OH, OW));

  int bad = rank == 0 ? dh_compare(out, want, N * OC * OH * OW, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
