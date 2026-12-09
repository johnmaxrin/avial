#include "driver_utils.h"
enum { IC = 3, OC = 4, IH = 8, IW = 8, KH = 3, KW = 3, OH = 6, OW = 6 };
void conv2d_unpart(MR4_T, MR4_T, MR4_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  static float in[IC * IH * IW], w[OC * IC * KH * KW];
  static float out[OC * OH * OW] = {0}, want[OC * OH * OW] = {0};
  dh_pattern(in, IC * IH * IW, 7, 11);
  dh_pattern(w, OC * IC * KH * KW, 5, 13);

  for (int oc = 0; oc < OC; oc++)
    for (int oh = 0; oh < OH; oh++)
      for (int ow = 0; ow < OW; ow++) {
        float acc = 0;
        for (int ic = 0; ic < IC; ic++)
          for (int kh = 0; kh < KH; kh++)
            for (int kw = 0; kw < KW; kw++)
              acc += in[ic * IH * IW + (oh + kh) * IW + (ow + kw)] *
                     w[oc * IC * KH * KW + ic * KH * KW + kh * KW + kw];
        want[(oc * OH + oh) * OW + ow] = acc;
      }

  conv2d_unpart(MR4(in, 1, IC, IH, IW), MR4(w, OC, IC, KH, KW),
                MR4(out, 1, OC, OH, OW));

  int bad = rank == 0 ? dh_compare(out, want, OC * OH * OW, 0.0f, 0.0f) : 0;
  return dh_finish(rank, bad);
}
