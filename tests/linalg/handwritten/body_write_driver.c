#include "driver_utils.h"
enum { N = 8 };
void body_write(MR1_T, MR1_T, MR1_T, MR1_T, MR1_T, MR1_T, MR1_T);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N], side[N], kept[N], before[N], sums[N], sides[N], after[N];
  float want_side[N], want_before[N], want_sums[N], want_after[N];
  for (int i = 0; i < N; i++) {
    a[i] = (float)(i + 1);
    // Sentinel: a write that does not reach a rank leaves it.
    side[i] = kept[i] = before[i] = sums[i] = sides[i] = after[i] = 99.0f;
  }
  for (int i = 0; i < N; i++) {
    float r = a[N - 1 - i];
    want_side[i] = r;
    want_before[i] = 2 * a[i];
    want_sums[i] = 3 * a[i];
    want_after[i] = 4 * r * r;
  }

  body_write(MR1(a, N), MR1(side, N), MR1(kept, N), MR1(before, N),
             MR1(sums, N), MR1(sides, N), MR1(after, N));

  int bad = 0;
  if (rank == 0) {
    bad += dh_compare(side, want_side, N, 0.0f, 0.0f);
    bad += dh_compare(kept, a, N, 0.0f, 0.0f);
    bad += dh_compare(before, want_before, N, 0.0f, 0.0f);
    bad += dh_compare(sums, want_sums, N, 0.0f, 0.0f);
    bad += dh_compare(sides, want_side, N, 0.0f, 0.0f);
    bad += dh_compare(after, want_after, N, 0.0f, 0.0f);
  }
  return dh_finish(rank, bad);
}
