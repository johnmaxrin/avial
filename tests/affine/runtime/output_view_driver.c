#include "driver_utils.h"

#define I32_R1 int32_t *, int32_t *, int64_t, int64_t, int64_t
extern void view(I32_R1, I32_R1, I32_R1, int64_t, int64_t);
extern void row_only(I32_R1, I32_R1);

static int check(const char *name, int32_t *data, int n, int start, int stride,
                 int length) {
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    int j = i - start;
    int written = j >= 0 && j % stride == 0 && j / stride < length;
    int want = written ? 1 + j / stride : -10 - i;
    if (data[i] != want) {
      fprintf(stderr, "%s[%d] got %d want %d\n", name, i, data[i], want);
      bad = 1;
    }
  }
  return bad;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int32_t a[8], b[12], control[12], c[16];
  for (int i = 0; i < 8; ++i)
    a[i] = i + 1;
  for (int i = 0; i < 12; ++i)
    b[i] = control[i] = -10 - i;
  for (int i = 0; i < 16; ++i)
    c[i] = -10 - i;
  row_only(MR1(a, 8), MR1(control, 12));
  view(MR1(a, 8), MR1(b, 12), MR2(c, 2, 8));
  if (!rank) {
    bad |= check("control", control, 12, 2, 1, 8);
    bad |= check("b", b, 12, 2, 1, 8);
    bad |= check("c", c, 16, 0, 1, 8);
  }
  return dh_finish(rank, bad);
}
