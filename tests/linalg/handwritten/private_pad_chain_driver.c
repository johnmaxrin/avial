#include "driver_utils.h"

void private_pad_chain(MR4_T, MR4_T);

static void reference(const float *in, float *out, int pool) {
  for (int n = 0; n < 5; ++n)
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        float acc = 0;
        for (int r = i - 1; r <= i + 1; ++r)
          for (int c = j - 1; c <= j + 1; ++c) {
            float v = r < 0 || r >= 4 || c < 0 || c >= 4
                          ? (pool ? 7 : -3)
                          : in[16 * n + 4 * r + c];
            acc = pool ? (acc > v ? acc : v) : acc + v;
          }
        out[16 * n + 4 * i + j] = acc;
      }
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  float input[130], saved[130], src[80], tmp[80], want[80], out[80];
  for (int step = 0; step < 2; ++step) {
    // Different strides and values per rank. The output must be computed
    // from the original root input. Neither descriptor may be written.
    int64_t stride = rank ? 6 : 5;
    for (int i = 0; i < 130; ++i)
      input[i] = -123456;
    for (int i = 0; i < 80; ++i) {
      src[i] = (i * 11 + 13 * step) % 37 - 17;
      input[1 + i / 4 * stride + i % 4] = src[i] + 1000 * rank;
      out[i] = -99999;
    }
    memcpy(saved, input, sizeof(input));
    reference(src, tmp, 0);
    reference(tmp, want, 1);
    private_pad_chain(input, input, 1, 5, 1, 4, 4, 4 * stride, 4 * stride,
                      stride, 1, MR4(out, 5, 1, 4, 4));
    bad += memcmp(input, saved, sizeof(input)) != 0;
    bad += dh_compare(out, want, 80, 0, 0);
  }
  return dh_finish(rank, bad);
}
