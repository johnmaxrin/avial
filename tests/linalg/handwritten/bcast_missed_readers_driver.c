#include "driver_utils.h"
#include <stdbool.h>
enum { N = 16 };
void loop_reader(MR1_T, MR1_T);
void select_reader(MR1_T, MR1_T, MR1_T, MR1_T, bool);
void with_call(MR1_T, MR1_T, MR1_T);
void global_in_call(MR1_T, MR1_T);
void pointer_reader(MR1_T, MR1_T, MR1_T);
void rows_in_loop(MR2_T, MR2_T);
void tick(void) {}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // @loop_reader: the results are gathered to rank 0.
  float buf[N], out[N], want_buf[N], want_out[N];
  for (int i = 0; i < N; i++) {
    buf[i] = want_buf[i] = (float)(i + 1);
    out[i] = want_out[i] = -1;
  }
  for (int t = 0; t < 3; t++) {
    for (int i = 0; i < N; i++)
      want_out[i] = want_buf[N - 1 - i];
    for (int i = 0; i < N; i++)
      want_buf[i] = 2 * want_out[i];
  }
  loop_reader(MR1(buf, N), MR1(out, N));
  if (rank == 0) {
    bad += dh_compare(buf, want_buf, N, 0, 0);
    bad += dh_compare(out, want_out, N, 0, 0);
  }

  // @select_reader and @with_call: the load runs on every rank, so every rank
  // checks it. a[5] = 2 * 6.
  float x[N], a[N], other[N], res1[1] = {-1}, res2[2] = {-1, -1};
  for (int i = 0; i < N; i++) {
    x[i] = (float)(i + 1);
    a[i] = other[i] = -1;
  }
  select_reader(MR1(x, N), MR1(a, N), MR1(other, N), MR1(res1, 1), true);
  for (int i = 0; i < N; i++)
    a[i] = -1;
  with_call(MR1(x, N), MR1(a, N), MR1(res2, 2));
  if (res1[0] != 12 || res2[0] != 12 || res2[1] != 12) {
    printf(
        "rank %d: select_reader res = %g, with_call res = {%g, %g} (want 12)\n",
        rank, res1[0], res2[0], res2[1]);
    fflush(stdout);
    bad++;
  }

  // @global_in_call and @pointer_reader: every rank reads the element too.
  float res3[1] = {-1}, res4[1] = {-1};
  global_in_call(MR1(x, N), MR1(res3, 1));
  for (int i = 0; i < N; i++)
    a[i] = -1;
  pointer_reader(MR1(x, N), MR1(a, N), MR1(res4, 1));
  if (res3[0] != 12 || res4[0] != 12) {
    printf("rank %d: global_in_call res = %g, pointer_reader res = %g "
           "(want 12)\n",
           rank, res3[0], res4[0]);
    fflush(stdout);
    bad++;
  }

  // @rows_in_loop: the result is gathered to rank 0.
  float m[N * N], f[N * N], want_m[N * N];
  for (int i = 0; i < N * N; i++) {
    m[i] = want_m[i] = (float)(i % 7) * 0.5f;
    f[i] = (float)(i % 5) * 0.25f + 0.5f;
  }
  for (int t = 0; t < 3; t++)
    for (int i = 0; i < N * N; i++)
      want_m[i] = want_m[i] * f[i] + f[i];
  rows_in_loop(MR2(m, N, N), MR2(f, N, N));
  if (rank == 0)
    bad += dh_compare(m, want_m, N * N, 1e-6f, 1e-6f);
  return dh_finish(rank, bad);
}
