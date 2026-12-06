// Single-threaded microbenchmarks for estimating a device's relative speed.
//
//   ./microbench triad <array_MB>   memory/cache bandwidth: a[i] = b[i] + s*c[i]
//   ./microbench fma                arithmetic throughput: independent multiply-adds
//
// Each test runs several times and reports the best (fastest) run, the usual
// practice for bandwidth/throughput benchmarks: it filters out interruptions.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// STREAM-style triad. Three arrays, each <array_MB> megabytes.
// Bytes moved per element: read b, read c, write a = 3 * 8 bytes.
static void triad(double array_mb) {
  size_t n = (size_t)(array_mb * 1024 * 1024 / sizeof(double));
  if (n < 1024) n = 1024;
  double *a = malloc(n * sizeof(double));
  double *b = malloc(n * sizeof(double));
  double *c = malloc(n * sizeof(double));
  for (size_t i = 0; i < n; i++) { a[i] = 0; b[i] = 1.0; c[i] = 2.0; }

  // Repeat the sweep enough times that one run moves ~2 GB.
  size_t sweeps = (size_t)(2e9 / (3.0 * 8 * n));
  if (sweeps < 1) sweeps = 1;
  const double s = 3.0;
  double best = 1e30;
  for (int rep = 0; rep < 5; rep++) {
    double t0 = now();
    for (size_t k = 0; k < sweeps; k++) {
      for (size_t i = 0; i < n; i++) a[i] = b[i] + s * c[i];
      __asm__ volatile("" ::: "memory");  // keep the compiler from merging sweeps
    }
    double t = now() - t0;
    if (t < best) best = t;
  }
  double gbps = 3.0 * 8 * n * sweeps / best / 1e9;
  // Print a value from the array so the work can't be optimized away.
  printf("triad %8.1f MB/array  %7.2f GB/s  (check %.1f)\n", array_mb, gbps, a[n / 2]);
  free(a); free(b); free(c);
}

// Arithmetic throughput: 16 independent chains of x = x * m + k, so the core
// can overlap them. Values stay in registers, so memory is not involved.
static void fma_test(void) {
  const long iters = 200000000;
  double best = 1e30, sink = 0;
  for (int rep = 0; rep < 5; rep++) {
    double x[16];
    for (int j = 0; j < 16; j++) x[j] = 1.0 + j * 1e-3;
    const double m = 0.999999, k = 1e-6;
    double t0 = now();
    for (long i = 0; i < iters; i++) {
      for (int j = 0; j < 16; j++) x[j] = x[j] * m + k;
    }
    double t = now() - t0;
    if (t < best) best = t;
    for (int j = 0; j < 16; j++) sink += x[j];
  }
  // 2 floating-point operations (multiply + add) per chain per iteration.
  double gflops = 2.0 * 16 * iters / best / 1e9;
  printf("fma   %7.2f GFLOP/s  (check %.3f)\n", gflops, sink);
}

int main(int argc, char **argv) {
  if (argc >= 3 && strcmp(argv[1], "triad") == 0) { triad(atof(argv[2])); return 0; }
  if (argc >= 2 && strcmp(argv[1], "fma") == 0) { fma_test(); return 0; }
  fprintf(stderr, "usage: %s triad <array_MB> | fma\n", argv[0]);
  return 1;
}
