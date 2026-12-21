// Edge cases of the driver helpers (tests/tools/driver_utils.h). With no
// argument it checks dh_compare, dh_pattern and MR4 and prints PASS; with
// "read PREFIX COUNT" it reads COUNT floats from PREFIX.bin with dh_read.
#include "driver_utils.h"

static int64_t mr4_stride0(MR4_T);
static int64_t mr4_stride0(float *alloc, float *data, int64_t offset,
                           int64_t s0, int64_t s1, int64_t s2, int64_t s3,
                           int64_t st0, int64_t st1, int64_t st2, int64_t st3) {
  (void)alloc, (void)data, (void)offset, (void)s0, (void)s1, (void)s2;
  (void)s3, (void)st1, (void)st2, (void)st3;
  return st0;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  if (argc == 4 && strcmp(argv[1], "read") == 0) {
    float *v = dh_read(argv[2], ".bin", (size_t)atoi(argv[3]));
    printf("read %s floats, first %g\n", argv[3], v[0]);
    free(v);
    MPI_Finalize();
    return 0;
  }
  int bad = 0;

  // Equal infinities match; opposite infinities, an infinity and a finite
  // value, and NaN do not.
  float inf[2] = {INFINITY, -INFINITY}, ninf[2] = {-INFINITY, INFINITY};
  float nan[1] = {NAN}, big[2] = {1e30f, -1e30f};
  double dinf[2] = {INFINITY, -INFINITY};
  if (dh_compare(inf, inf, 2, 1e-4f, 1e-4f) != 0 ||
      dh_compare_f64(dinf, dinf, 2, 1e-4, 1e-4) != 0) {
    printf("equal infinities counted as mismatches\n");
    bad++;
  }
  if (dh_compare(inf, ninf, 2, 1e-4f, 1e-4f) != 2 ||
      dh_compare(big, inf, 2, 1e-4f, 1e-4f) != 2 ||
      dh_compare(inf, big, 2, 1e-4f, 1e-4f) != 2 ||
      dh_compare(nan, nan, 1, 1e-4f, 1e-4f) != 1) {
    printf("unequal infinities or NaN not counted as mismatches\n");
    bad++;
  }
  dh_report_max_diff(0, inf, inf, 2, sizeof(float));

  // Values stay in [-(mod/2), (mod-1)/2]/4 also where i * mul exceeds INT_MAX.
  size_t n = 2000000;
  float *buf = malloc(n * sizeof(float));
  dh_pattern(buf, n, 2000, 11);
  float lo = buf[0], hi = buf[0];
  for (size_t i = 0; i < n; i++) {
    lo = buf[i] < lo ? buf[i] : lo;
    hi = buf[i] > hi ? buf[i] : hi;
  }
  free(buf);
  if (lo < -1.25f || hi > 1.25f) {
    printf("dh_pattern(n=%zu, mul=2000, mod=11): values in [%g, %g]\n", n, lo,
           hi);
    bad++;
  }

  // MR4's strides of a 1 x 2048 x 2048 x 1024 memref do not fit in int.
  volatile int b = 2048, c = 2048, d = 1024;
  float x = 0;
  int64_t stride = mr4_stride0(MR4(&x, 1, b, c, d));
  if (stride != (int64_t)1 << 32) {
    printf("MR4 stride 0 of 1x2048x2048x1024: %lld\n", (long long)stride);
    bad++;
  }

  puts(bad ? "FAIL" : "PASS");
  MPI_Finalize();
  return bad ? 1 : 0;
}
