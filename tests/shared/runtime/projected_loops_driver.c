#include "driver_utils.h"

typedef void Kernel(MR4_T, MR4_T, MR4_T);
extern Kernel mapped_then_scf, affine_window, scf_then_mapped;

enum { N = 8 * 66 * 66, K = 2 * 8 * 3 * 3, M = 2 * 64 * 64 };

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  Kernel *cases[] = {mapped_then_scf, affine_window, scf_then_mapped};
  float input[N], filter[K], actual[M], expected[M];
  for (int round = 0; round < 2; ++round) {
    dh_pattern(input, N, 5 + round, 31);
    dh_pattern(filter, K, 7 + round, 23);
    // Every partial sum is exact in f32. The seed is also the global row
    // used as a bias in the affine and SCF consumers.
    for (int f = 0; f < 2; ++f)
      for (int h = 0; h < 64; ++h)
        for (int w = 0; w < 64; ++w) {
          float sum = h;
          for (int c = 0; c < 8; ++c)
            for (int ky = 0; ky < 3; ++ky)
              for (int kx = 0; kx < 3; ++kx) {
                float value = input[(c * 66 + h + ky) * 66 + w + kx];
                sum +=
                    (value + value) * filter[((f * 8 + c) * 3 + ky) * 3 + kx];
              }
          expected[(f * 64 + h) * 64 + w] = sum;
        }
    int poison = rank && argc == 2 && !strcmp(argv[1], "--root-inputs");
    if (poison) {
      for (int i = 0; i < N; ++i)
        input[i] = NAN;
      for (int i = 0; i < K; ++i)
        filter[i] = NAN;
    }
    for (int k = 0; k < 3; ++k) {
      for (int i = 0; i < M; ++i)
        actual[i] = !poison && k == 2 ? (i / 64) % 64 : NAN;
      cases[k](MR4(input, 1, 8, 66, 66), MR4(filter, 2, 8, 3, 3),
               MR4(actual, 1, 2, 64, 64));
      if (rank == 0 && dh_compare(actual, expected, M, 0, 0)) {
        fprintf(stderr, "projected loop %d, round %d failed\n", k, round);
        bad = 1;
      }
    }
  }
  return dh_finish(rank, bad);
}
