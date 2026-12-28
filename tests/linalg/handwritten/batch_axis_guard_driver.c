#include "driver_utils.h"

enum { B = 3, S = 5, H = 2, D = 2, E = H * D, N = B * S * E };
#define MR3_T                                                                  \
  float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,      \
      int64_t
#define MR3(p, a, b, c) (p), (p), 0, (a), (b), (c), (b) * (c), (c), 1
void odd_heads(MR3_T, MR3_T);
void observed_projection(MR3_T, MR3_T, MR3_T);
void escaping_transpose(MR3_T, MR3_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  float in[N], saved[N], heads[N], out[N], wantSaved[N], wantHeads[N],
      wantOut[N];
  for (int b = 0; b < B; ++b)
    for (int s = 0; s < S; ++s) {
      float sum = 0;
      for (int k = 0; k < E; ++k) {
        int i = (b * S + s) * E + k;
        in[i] = i + 100 * rank;
        saved[i] = heads[i] = out[i] = -99999;
        wantSaved[(s * B + b) * E + k] = 2 * i;
        wantHeads[((b * H + k / D) * S + s) * D + k % D] = 2 * i;
        sum += 2 * i;
      }
      for (int k = 0; k < E; ++k)
        wantOut[(b * S + s) * E + k] = sum;
    }
  // Sequence-major row 12 takes its first value from row 13.
  wantOut[4 * E] = wantOut[(S + 4) * E];
  odd_heads(MR3(in, B, S, E), MR3(heads, B * H, S, D));
  observed_projection(MR3(in, B, S, E), MR3(saved, S, B, E), MR3(out, B, S, E));
  bad += dh_compare(heads, wantHeads, N, 0, 0);
  bad += dh_compare(saved, wantSaved, N, 0, 0);
  bad += dh_compare(out, wantOut, N, 0, 0);
  for (int i = 0; i < N; ++i)
    saved[i] = -99999;
  escaping_transpose(MR3(in, B, S, E), MR3(saved, S, B, E));
  if (rank == 0)
    bad += dh_compare(saved, wantSaved, N, 0, 0);
  return dh_finish(rank, bad);
}
