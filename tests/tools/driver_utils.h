// Helpers for MPI C drivers. Memrefs are passed as expanded descriptor args (no
// emit_c_interface).
#pragma once
#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MR1(p, n) (p), (p), (int64_t)0, (int64_t)(n), (int64_t)1
#define MR2(p, r, c)                                                           \
  (p), (p), (int64_t)0, (int64_t)(r), (int64_t)(c), (int64_t)(c), (int64_t)1
#define MR4(p, a, b, c, d)                                                     \
  (p), (p), (int64_t)0, (int64_t)(a), (int64_t)(b), (int64_t)(c),              \
      (int64_t)(d), (int64_t)((b) * (c) * (d)), (int64_t)((c) * (d)),          \
      (int64_t)(d), (int64_t)1
// Matching C parameter lists for lowered MLIR memref arguments.
#define MR1_T float *, float *, int64_t, int64_t, int64_t
#define MR2_T float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t
#define MR4_T                                                                  \
  float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,      \
      int64_t, int64_t, int64_t

// Deterministic quarter-integer data in [-(mod/2), mod/2]/4: sums stay exact in
// f32, so results don't depend on summation order and drivers can compare with
// zero tolerance.
static void dh_pattern(float *buf, size_t n, int mul, int mod) {
  for (size_t i = 0; i < n; i++)
    buf[i] = (float)((int)(i * mul) % mod - mod / 2) / 4.0f;
}

// Row-major reference: c[m x n] = a[m x k] * b[k x n].
static void dh_matmul_ref(const float *a, const float *b, float *c, int m,
                          int k, int n) {
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      float acc = 0.0f;
      for (int p = 0; p < k; p++)
        acc += a[i * k + p] * b[p * n + j];
      c[i * n + j] = acc;
    }
}

// Reads n elements of elem_size bytes from <prefix><suffix>.
static void *dh_read_raw(const char *prefix, const char *suffix,
                         size_t elem_size, size_t n) {
  char path[1024];
  snprintf(path, sizeof path, "%s%s", prefix, suffix);
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  void *buf = malloc(n * elem_size);
  if (!buf) {
    fprintf(stderr, "oom reading %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  if (fread(buf, elem_size, n, f) != n) {
    fprintf(stderr, "short read %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  fclose(f);
  return buf;
}

static float *dh_read(const char *prefix, const char *suffix, size_t n) {
  return (float *)dh_read_raw(prefix, suffix, sizeof(float), n);
}

// returns number of mismatching elements (NaN counts as a mismatch)
static int dh_compare(const float *got, const float *want, size_t n, float rtol,
                      float atol) {
  int bad = 0;
  for (size_t i = 0; i < n; i++) {
    float d = fabsf(got[i] - want[i]);
    if (!(d <= atol + rtol * fabsf(want[i]))) {
      if (bad < 5)
        fprintf(stderr, "mismatch[%zu]: got %g want %g\n", i, got[i], want[i]);
      bad++;
    }
  }
  return bad;
}

static int dh_compare_f64(const double *got, const double *want, size_t n,
                          double rtol, double atol) {
  int bad = 0;
  for (size_t i = 0; i < n; i++) {
    double d = fabs(got[i] - want[i]);
    if (!(d <= atol + rtol * fabs(want[i]))) {
      if (bad < 5)
        fprintf(stderr, "mismatch[%zu]: got %g want %g\n", i, got[i], want[i]);
      bad++;
    }
  }
  return bad;
}

// Exact comparison of n elements of elem_size bytes (integers, booleans).
static int dh_compare_exact(const void *got, const void *want, size_t elem_size,
                            size_t n) {
  const unsigned char *g = (const unsigned char *)got;
  const unsigned char *w = (const unsigned char *)want;
  int bad = 0;
  for (size_t i = 0; i < n; i++)
    if (memcmp(g + i * elem_size, w + i * elem_size, elem_size) != 0) {
      if (bad < 5)
        fprintf(stderr, "mismatch[%zu]\n", i);
      bad++;
    }
  return bad;
}

// Prints the largest absolute difference of output `index` (float or double).
static void dh_report_max_diff(int index, const void *got, const void *want,
                               size_t n, size_t elem_size) {
  double max_diff = 0.0;
  for (size_t i = 0; i < n; i++) {
    double g = elem_size == sizeof(double) ? ((const double *)got)[i]
                                           : ((const float *)got)[i];
    double w = elem_size == sizeof(double) ? ((const double *)want)[i]
                                           : ((const float *)want)[i];
    double d = fabs(g - w);
    if (isnan(d)) { // a NaN anywhere is the result
      max_diff = d;
      break;
    }
    if (d > max_diff)
      max_diff = d;
  }
  printf("output %d: max abs diff %g\n", index, max_diff);
}

// Every rank contributes its error count; fail if any rank found a mismatch.
static int dh_finish(int rank, int bad) {
  int any_bad = 0;
  MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0)
    puts(any_bad ? "FAIL" : "PASS");
  MPI_Finalize();
  return any_bad ? 1 : 0;
}
