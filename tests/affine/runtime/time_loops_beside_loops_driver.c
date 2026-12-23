#include "driver_utils.h"
enum { N = 15 }; // the size of the buffers in time_loops_beside_loops.mlir
void before_and_after(MR1_T, MR1_T, MR1_T, MR1_T);
void two_time_loops(MR1_T, MR1_T, MR1_T);
void scalars_around(MR1_T, MR1_T, MR1_T);

static int rank, bad;

// Node 0 has the results.
static void check(const char *name, const float *got, const float *want) {
  if (rank != 0 || dh_compare(got, want, N, 0.0f, 0.0f) == 0)
    return;
  fprintf(stderr, "%s is wrong\n", name);
  bad = 1;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float a[N], b[N], c[N] = {0}, d[N], s[N];
  float wa[N], wb[N], wc[N] = {0}, wd[N], ws[N];
  dh_pattern(a, N, 7, 23);
  dh_pattern(b, N, 5, 31);
  dh_pattern(d, N, 11, 29);
  dh_pattern(s, N, 3, 37);
  memcpy(wd, d, sizeof d);
  memcpy(ws, s, sizeof s);

  {
    for (int i = 0; i < N; i++)
      wb[i] = 2 * a[i];
    for (int t = 0; t < 4; t++) {
      for (int i = 1; i < N - 1; i++)
        wc[i] = wb[i - 1] + wb[i + 1];
      for (int i = 1; i < N - 1; i++)
        wb[i] = wc[i];
    }
    for (int i = 0; i < N; i++)
      wd[i] += wb[N - 1 - i];
    before_and_after(MR1(a, N), MR1(b, N), MR1(c, N), MR1(d, N));
    check("before_and_after b", b, wb);
    check("before_and_after c", c, wc);
    check("before_and_after d", d, wd);
  }
  // Only node 0 has them, and the next functions read them.
  MPI_Bcast(b, N, MPI_FLOAT, 0, MPI_COMM_WORLD);
  memcpy(wb, b, sizeof b);
  memcpy(wa, a, sizeof a);
  {
    float tmp[N];
    for (int t = 0; t < 3; t++) {
      for (int i = 0; i < N; i++)
        tmp[i] = wa[N - 1 - i];
      for (int i = 0; i < N; i++)
        wa[i] += tmp[i];
    }
    for (int i = 0; i < N; i++)
      ws[0] += tmp[i];
    for (int t = 0; t < 2; t++) {
      for (int i = 0; i < N; i++)
        tmp[i] = ws[0] + wb[N - 1 - i];
      for (int i = 0; i < N; i++)
        wb[i] = tmp[i] * 0.5f;
    }
    two_time_loops(MR1(a, N), MR1(b, N), MR1(s, N));
    check("two_time_loops a", a, wa);
    check("two_time_loops b", b, wb);
    check("two_time_loops s", s, ws);
  }
  MPI_Bcast(a, N, MPI_FLOAT, 0, MPI_COMM_WORLD);
  memcpy(wa, a, sizeof a);
  memcpy(ws, s, sizeof s);
  {
    ws[1] = wa[3];
    for (int i = 0; i < N; i++)
      wb[i] = ws[1];
    for (int t = 1; t < 4; t++) {
      for (int i = 0; i < N; i++)
        wa[i] = wb[N - 1 - i] + ws[t];
      for (int i = 0; i < N; i++)
        wb[i] = wa[i];
    }
    ws[0] = wa[9];
    scalars_around(MR1(a, N), MR1(b, N), MR1(s, N));
    check("scalars_around a", a, wa);
    check("scalars_around b", b, wb);
    check("scalars_around s", s, ws);
  }

  return dh_finish(rank, bad);
}
