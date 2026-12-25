#include "driver_utils.h"
enum { R = 5, C = 4, N1 = R * C, R2 = 4, N2 = R2 * C };
void view_copy_bcast(MR2_T, MR2_T, MR2_T, MR2_T, MR1_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N1], b[N1], t1[N1], t2[N1], c1[N1], c2[N2], out[N2];
  float want1[N1], want2[N2], want_out[N2];
  for (int i = 0; i < N1; i++) {
    a[i] = (float)((i * 7) % 11 - 5) / 4.0f;
    b[i] = (float)((i * 5) % 13 - 6) / 4.0f;
    t1[i] = 99.0f;
    t2[i] = 99.0f;
    c1[i] = 99.0f;
    want1[i] = a[i] + b[i];
  }
  for (int i = 0; i < N2; i++) {
    c2[i] = 99.0f;
    out[i] = 99.0f;
    want2[i] = a[i + C] + want1[i + C];
    want_out[i] = 2.0f * want2[i];
  }

  view_copy_bcast(MR2(a, R, C), MR2(b, R, C), MR2(t1, R, C), MR2(t2, R, C),
                  MR1(c1, N1), MR2(c2, R2, C), MR2(out, R2, C));

  int bad = dh_compare(c1, want1, N1, 0.0f, 0.0f);
  bad += dh_compare(c2, want2, N2, 0.0f, 0.0f);
  if (rank == 0)
    bad += dh_compare(out, want_out, N2, 0.0f, 0.0f);
  return dh_finish(rank, bad);
}
