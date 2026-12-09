// Helpers for MPI C drivers. Memrefs are passed as expanded descriptor args (no
// emit_c_interface).
#pragma once
#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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

static float *dh_read(const char *prefix, const char *suffix, size_t n) {
  char path[1024];
  snprintf(path, sizeof path, "%s%s", prefix, suffix);
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  float *buf = (float *)malloc(n * sizeof(float));
  if (!buf) {
    fprintf(stderr, "oom reading %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  if (fread(buf, sizeof(float), n, f) != n) {
    fprintf(stderr, "short read %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  fclose(f);
  return buf;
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

// Every rank contributes its error count; fail if any rank found a mismatch.
static int dh_finish(int rank, int bad) {
  int any_bad = 0;
  MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (rank == 0)
    puts(any_bad ? "FAIL" : "PASS");
  MPI_Finalize();
  return any_bad ? 1 : 0;
}
