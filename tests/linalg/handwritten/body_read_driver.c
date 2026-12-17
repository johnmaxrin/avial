#include "driver_utils.h"
enum { R = 5, C = 3, G = 6 };
void body_read(MR2_T, MR2_T, MR2_T, MR2_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  const int rows[G] = {4, 3, 2, 1, 0, 4};
  float a[R * C], gather[G * C], pair[R * C], again[G * C];
  float want_gather[G * C], want_pair[R * C], want_again[G * C];
  for (int i = 0; i < R * C; i++) {
    a[i] = (float)(i + 1);
    pair[i] = 99.0f; // sentinel: a missing gather leaves it
  }
  for (int i = 0; i < G * C; i++)
    gather[i] = again[i] = 99.0f;
  for (int i = 0; i < G; i++)
    for (int j = 0; j < C; j++) {
      float x = a[rows[i] * C + j];
      want_gather[i * C + j] = 2 * x;
      want_again[i * C + j] = x * x;
    }
  for (int i = 0; i < R; i++)
    for (int j = 0; j < C; j++)
      want_pair[i * C + j] = 2 * a[i * C + j] + 2 * a[(R - 1 - i) * C + j];

  body_read(MR2(a, R, C), MR2(gather, G, C), MR2(pair, R, C), MR2(again, G, C));

  int bad = 0;
  if (rank == 0) {
    bad += dh_compare(gather, want_gather, G * C, 0.0f, 0.0f);
    bad += dh_compare(pair, want_pair, R * C, 0.0f, 0.0f);
    bad += dh_compare(again, want_again, G * C, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
