#include "driver_utils.h"

enum { B = 4, S = 5, H = 2, D = 3, E = H * D, N = B * S * E };
#define MR3_T                                                                  \
  float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,      \
      int64_t
void batch_axis_chain(MR3_T, MR3_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  float in[N], saved[N], out[N], want[N];
  for (int call = 0; call < 3; ++call) {
    // A, B, A on root, with a different input on every peer each call.
    for (int b = 0; b < B; ++b)
      for (int s = 0; s < S; ++s) {
        float sums[3 * E] = {0};
        for (int k = 0; k < E; ++k) {
          int i = (b * S + s) * E + k;
          float x = (i * 11 + 13 * (call % 2)) % 37 - 17;
          in[i] = x + (100 + call) * rank;
          out[i] = -99999;
          for (int j = 0; j < 3 * E; ++j)
            sums[j] += 2 * x * ((k + 2 * j) % 7 - 3);
        }
        for (int j = 0; j < 3 * E; ++j)
          sums[j] += j + b;
        for (int h = 0; h < H; ++h)
          for (int d = 0; d < D; ++d) {
            int j = h * D + d;
            want[((b * H + h) * S + s) * D + d] =
                sums[j] * sums[j + E] + sums[j + 2 * E];
          }
      }
    memcpy(saved, in, sizeof(in));
    batch_axis_chain(in, in, 0, B, S, E, S * E, E, 1, out, out, 0, B * H, S, D,
                     S * D, D, 1);
    bad += memcmp(in, saved, sizeof(in)) != 0;
    bad += dh_compare(out, want, N, 0, 0);
  }
  return dh_finish(rank, bad);
}
