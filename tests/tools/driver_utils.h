// Shared helpers for per-kernel drivers (driver.c next to each test).
// The DRIVER owns MPI_Init/MPI_Finalize; lower_linalg_to_llvmir.sh strips them from the kernel.
// Assumes the default LLVM calling convention: each memref arg is expanded to
// (alloc, aligned, offset, sizes..., strides...). If you use llvm.emit_c_interface instead, change these macros.
#pragma once
#include <mpi.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Runtime for memref.copy lowered to a call: memrefCopy(elemSize, src, dst)
// with unranked descriptors {int64_t rank; void *descriptor}, where each
// descriptor is {void *basePtr; void *data; int64_t offset; int64_t sizes[rank];
// int64_t strides[rank]}. Non-static: the kernel object references this symbol.
void memrefCopy(int64_t elemSize, const void *srcArg, const void *dstArg) {
  const int64_t *sr = (const int64_t *)srcArg;
  const int64_t *dr = (const int64_t *)dstArg;
  int64_t rank = sr[0];
  if (rank != dr[0]) { fprintf(stderr, "memrefCopy: rank mismatch\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
  const char *sdesc = *(const char *const *)(sr + 1);
  const char *ddesc = *(const char *const *)(dr + 1);
  const char *sdata = ((void *const *)sdesc)[1];
  const char *ddata = ((void *const *)ddesc)[1];
  const int64_t *si = (const int64_t *)(sdesc + 2 * sizeof(void *));
  const int64_t *di = (const int64_t *)(ddesc + 2 * sizeof(void *));
  sdata += si[0] * elemSize;
  ddata += di[0] * elemSize;
  const int64_t *ssz = si + 1, *sstr = ssz + rank;
  const int64_t *dsz = di + 1, *dstr = dsz + rank;
  for (int64_t r = 0; r < rank; r++)
    if (ssz[r] == 0 || dsz[r] == 0) return;
  int64_t idx[16];
  if (rank > 16) { fprintf(stderr, "memrefCopy: rank > 16\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
  memset(idx, 0, sizeof idx);
  for (;;) {
    int64_t so = 0, dof = 0;
    for (int64_t r = 0; r < rank; r++) { so += idx[r] * sstr[r]; dof += idx[r] * dstr[r]; }
    memcpy((char *)ddata + dof * elemSize, sdata + so * elemSize, elemSize);
    int64_t r = rank - 1;
    while (r >= 0 && ++idx[r] >= ssz[r]) { idx[r] = 0; r--; }
    if (r < 0) break;
  }
}


#define MR1(p, n)        (p), (p), (int64_t)0, (int64_t)(n), (int64_t)1
#define MR2(p, r, c)     (p), (p), (int64_t)0, (int64_t)(r), (int64_t)(c), (int64_t)(c), (int64_t)1
#define MR4(p, a, b, c, d) (p), (p), (int64_t)0, (int64_t)(a), (int64_t)(b), (int64_t)(c), (int64_t)(d), \
                           (int64_t)((b) * (c) * (d)), (int64_t)((c) * (d)), (int64_t)(d), (int64_t)1
// matching parameter lists for declaring the kernel
#define MR1_T float *, float *, int64_t, int64_t, int64_t
#define MR2_T float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t
#define MR4_T float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t

static float *dh_read(const char *prefix, const char *suffix, size_t n) {
  char path[1024];
  snprintf(path, sizeof path, "%s%s", prefix, suffix);
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); MPI_Abort(MPI_COMM_WORLD, 2); }
  float *buf = (float *)malloc(n * sizeof(float));
  if (fread(buf, sizeof(float), n, f) != n) { fprintf(stderr, "short read %s\n", path); MPI_Abort(MPI_COMM_WORLD, 2); }
  fclose(f);
  return buf;
}

// returns number of mismatching elements (NaN counts as a mismatch)
static int dh_compare(const float *got, const float *want, size_t n, float rtol, float atol) {
  int bad = 0;
  for (size_t i = 0; i < n; i++) {
    float d = fabsf(got[i] - want[i]);
    if (!(d <= atol + rtol * fabsf(want[i]))) {
      if (bad < 5) fprintf(stderr, "mismatch[%zu]: got %g want %g\n", i, got[i], want[i]);
      bad++;
    }
  }
  return bad;
}

// rank 0 decides; every rank returns the same exit code
static int dh_finish(int rank, int bad) {
  MPI_Bcast(&bad, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank == 0) puts(bad ? "FAIL" : "PASS");
  MPI_Finalize();
  return bad ? 1 : 0;
}
