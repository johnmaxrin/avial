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
// The strides are computed in int64_t: a product of int sizes can overflow int.
#define MR4(p, a, b, c, d)                                                     \
  (p), (p), (int64_t)0, (int64_t)(a), (int64_t)(b), (int64_t)(c),              \
      (int64_t)(d), (int64_t)(b) * (int64_t)(c) * (int64_t)(d),                \
      (int64_t)(c) * (int64_t)(d), (int64_t)(d), (int64_t)1
// Matching C parameter lists for lowered MLIR memref arguments.
#define MR1_T float *, float *, int64_t, int64_t, int64_t
#define MR2_T float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t
#define MR4_T                                                                  \
  float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,      \
      int64_t, int64_t, int64_t

// Deterministic quarter-integer data in [-(mod/2), (mod-1)/2]/4 (mod > 0): sums
// stay exact in f32, so results don't depend on summation order and drivers can
// compare with zero tolerance. The index arithmetic is unsigned and wraps the
// same way for every n, so the values stay in that range.
static void dh_pattern(float *buf, size_t n, int mul, int mod) {
  for (size_t i = 0; i < n; i++)
    buf[i] =
        (float)((long long)((i * (size_t)mul) % (size_t)mod) - mod / 2) / 4.0f;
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

// Reads n elements of elem_size bytes from <prefix><suffix>, which must hold
// exactly that many bytes: a file of another size means that the export and
// the driver disagree about a shape.
static void *dh_read_raw(const char *prefix, const char *suffix,
                         size_t elem_size, size_t n) {
  char path[4096];
  int len = snprintf(path, sizeof path, "%s%s", prefix, suffix);
  if (len < 0 || (size_t)len >= sizeof path) {
    fprintf(stderr, "path too long: %s%s\n", prefix, suffix);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  if (elem_size && n > SIZE_MAX / elem_size) {
    fprintf(stderr, "%s: %zu elements of %zu bytes do not fit in memory\n",
            path, n, elem_size);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  size_t bytes = n * elem_size;
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  long size = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
  if (size < 0 || fseek(f, 0, SEEK_SET) != 0) {
    fprintf(stderr, "cannot tell the size of %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  if ((unsigned long)size != bytes) {
    fprintf(stderr, "%s holds %ld bytes, expected %zu (%zu x %zu)\n", path,
            size, bytes, n, elem_size);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  void *buf = malloc(bytes ? bytes : 1); // malloc(0) may return NULL
  if (!buf) {
    fprintf(stderr, "oom reading %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  if (fread(buf, 1, bytes, f) != bytes) {
    fprintf(stderr, "short read %s\n", path);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  fclose(f);
  return buf;
}

static float *dh_read(const char *prefix, const char *suffix, size_t n) {
  return (float *)dh_read_raw(prefix, suffix, sizeof(float), n);
}

// returns number of mismatching elements (NaN counts as a mismatch). Equal
// values, infinities included, match; an infinity matches nothing else (its
// relative tolerance would be infinite).
static int dh_compare(const float *got, const float *want, size_t n, float rtol,
                      float atol) {
  int bad = 0;
  for (size_t i = 0; i < n; i++) {
    if (got[i] == want[i]) // inf - inf would be NaN
      continue;
    float d = fabsf(got[i] - want[i]);
    if (isinf(got[i]) || isinf(want[i]) ||
        !(d <= atol + rtol * fabsf(want[i]))) {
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
    if (got[i] == want[i])
      continue;
    double d = fabs(got[i] - want[i]);
    if (isinf(got[i]) || isinf(want[i]) ||
        !(d <= atol + rtol * fabs(want[i]))) {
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
    if (g == w) // equal infinities differ by 0, not by inf - inf = NaN
      continue;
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

// Query after the call, once the schedule has built its rank map. A model
// with no distributed schedule runs locally and may link without the runtime.
int dhir_runtime_rank_node(int rank, const char **nodeId, int *gpuCount)
    __attribute__((weak));
static int dh_is_result_root(int rank) {
  const char *id;
  int gpus;
  int node =
      dhir_runtime_rank_node ? dhir_runtime_rank_node(rank, &id, &gpus) : -1;
  return node < 0 ? rank == 0 : node == 0;
}

// Benchmarking, for emit_driver.py --bench and hand-written drivers. The PMPI
// profiler (libs/dhirProfile.h, linked by build_and_run_mpi.sh --profile) is
// optional: these weak declarations are null when it is not linked.
void dhir_prof_reset(void) __attribute__((weak));
void dhir_prof_report(void) __attribute__((weak));

typedef struct {
  double first_ms, sum_ms, min_ms, max_ms;
  int iters;
} dh_bench_t;

// Starts the timed calls: every rank meets at a barrier, then the profiler's
// counters are reset, so they hold exactly the timed calls. first_ms is the
// first call's time, reported separately (it includes one-time setup).
static void dh_bench_begin(dh_bench_t *b, double first_ms) {
  b->first_ms = first_ms;
  b->sum_ms = 0.0;
  b->min_ms = INFINITY;
  b->max_ms = 0.0;
  b->iters = 0;
  MPI_Barrier(MPI_COMM_WORLD);
  if (dhir_prof_reset)
    dhir_prof_reset();
}

// Adds one timed call.
static void dh_bench_add(dh_bench_t *b, double ms) {
  b->sum_ms += ms;
  b->min_ms = ms < b->min_ms ? ms : b->min_ms;
  b->max_ms = ms > b->max_ms ? ms : b->max_ms;
  b->iters++;
}

// Collective. Prints the profile if the profiler is linked, then gathers every
// rank's timings to rank 0, which prints one DHIR_BENCH line per rank and
// DHIR_BENCH_MAX, the largest of each value over the ranks (the per-call time
// of the job is the slowest rank's).
static void dh_bench_end(int rank, const dh_bench_t *b) {
  if (dhir_prof_report)
    dhir_prof_report();
  int size;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  double mine[4] = {b->first_ms, b->iters ? b->sum_ms / b->iters : 0.0,
                    b->iters ? b->min_ms : 0.0, b->max_ms};
  double *all = rank == 0 ? (double *)malloc(sizeof mine * size) : NULL;
  if (rank == 0 && !all) {
    fprintf(stderr, "dh_bench_end: out of memory\n");
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  MPI_Gather(mine, 4, MPI_DOUBLE, all, 4, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (rank != 0)
    return;
  double top[4] = {0.0, 0.0, 0.0, 0.0};
  for (int r = 0; r < size; r++) {
    const double *v = all + 4 * r;
    printf("DHIR_BENCH,rank=%d,iters=%d,first_ms=%.4f,mean_ms=%.4f,"
           "min_ms=%.4f,max_ms=%.4f\n",
           r, b->iters, v[0], v[1], v[2], v[3]);
    for (int i = 0; i < 4; i++)
      top[i] = v[i] > top[i] ? v[i] : top[i];
  }
  printf("DHIR_BENCH_MAX,iters=%d,first_ms=%.4f,mean_ms=%.4f,min_ms=%.4f,"
         "max_ms=%.4f\n",
         b->iters, top[0], top[1], top[2], top[3]);
  fflush(stdout);
  free(all);
}

// Defined by the mock GPU runtime (tests/tools/mock_gpu), whose kernels do not
// run: results are then not checked.
int dhir_mock_gpu_active(void) __attribute__((weak));

// Every rank contributes two error counts: `bad` counts mismatches of what the
// kernels computed, and `host_bad` counts failed checks that do not depend on
// it (memory growth, runtime queries, ...). The job fails if any rank has
// either. Under the mock GPU runtime, kernels do not run, so `bad` is ignored,
// but `host_bad` still fails the job.
static int dh_finish_host(int rank, int bad, int host_bad) {
  int mine[2] = {bad, host_bad}, any[2] = {0, 0};
  MPI_Allreduce(mine, any, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  int failed = any[0] || any[1];
  if (dhir_mock_gpu_active && dhir_mock_gpu_active()) {
    failed = any[1] != 0;
    if (rank == 0)
      puts(failed ? "FAIL (a host-side check failed under the mock GPU runtime)"
                  : "MOCK-GPU-DONE (results not checked: kernels do not run "
                    "under the mock GPU runtime)");
  } else if (rank == 0) {
    puts(failed ? "FAIL" : "PASS");
  }
  MPI_Finalize();
  return failed ? 1 : 0;
}

// For drivers whose checks all depend on what the kernels computed.
static int dh_finish(int rank, int bad) { return dh_finish_host(rank, bad, 0); }
