// Shared by the drivers of the Polybench kernels. A driver declares the
// kernel's arrays, `reference`, the same loops in C, and `kernel`, which calls
// the compiled function; pb_main runs both on the same data and compares every
// array, those the kernel only reads included.
#pragma once
#include "driver_utils.h"

// The reference does the same operations in the same order, so the results are
// compared exactly; fusing them would round differently.
#pragma STDC FP_CONTRACT OFF

// The element type of a kernel's arrays.
#ifndef PB_REAL
#define PB_REAL float
#endif
typedef PB_REAL real;

// The memref arguments of a kernel, as parameter types and for a C array.
#define PB1_T real *, real *, int64_t, int64_t, int64_t
#define PB2_T real *, real *, int64_t, int64_t, int64_t, int64_t, int64_t
#define PB3_T                                                                  \
  real *, real *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t
#define PB_DIM(a) ((int64_t)(sizeof(a) / sizeof(a)[0]))
#define PB1(a) a, a, 0, PB_DIM(a), 1
#define PB2(a) a[0], a[0], 0, PB_DIM(a), PB_DIM(a[0]), PB_DIM(a[0]), 1
#define PB3(a)                                                                 \
  a[0][0], a[0][0], 0, PB_DIM(a), PB_DIM(a[0]), PB_DIM(a[0][0]),               \
      PB_DIM(a[0]) * PB_DIM(a[0][0]), PB_DIM(a[0][0]), 1

typedef struct {
  const char *name;
  real *data;
  size_t size;
} pb_array;
#define PB_ARRAY(a) {#a, (real *)(a), sizeof(a) / sizeof(real)}

// Values between -2 and 2, none of them 0, that differ between neighbours in
// every dimension and between the arrays.
static void pb_init(pb_array array, int index) {
  for (size_t i = 0; i < array.size; i++)
    array.data[i] =
        (real)((long)((i * 37 + (size_t)index * 53 + 11) % 127) - 63) / 32 +
        (real)1 / 64;
}

// `prepare`, if not null, changes the initial values.
static int pb_main(int argc, char **argv, void (*prepare)(void),
                   void (*reference)(void), void (*kernel)(void),
                   const pb_array *arrays, int num_arrays) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0, broken = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  real *want[16];
  int changed = 0;
  for (int i = 0; i < num_arrays; i++)
    pb_init(arrays[i], i);
  if (prepare)
    prepare();
  for (int i = 0; i < num_arrays; i++) {
    want[i] = (real *)malloc(arrays[i].size * sizeof(real));
    memcpy(want[i], arrays[i].data, arrays[i].size * sizeof(real));
  }
  reference();
  for (int i = 0; i < num_arrays; i++)
    for (size_t j = 0; j < arrays[i].size; j++) {
      real initial = want[i][j];
      want[i][j] = arrays[i].data[j];
      arrays[i].data[j] = initial;
      changed |= want[i][j] != initial;
      broken |= !isfinite(want[i][j]);
    }
  if (!changed || broken) {
    fprintf(stderr, "the reference changes nothing or overflows\n");
    broken = 1;
  }

  kernel();
  // Node 0 has the results.
  for (int i = 0; i < num_arrays && rank == 0; i++) {
    int wrong = 0;
    for (size_t j = 0; j < arrays[i].size; j++)
      if (arrays[i].data[j] != want[i][j] && wrong++ < 5)
        fprintf(stderr, "%s[%zu]: got %.9g want %.9g\n", arrays[i].name, j,
                (double)arrays[i].data[j], (double)want[i][j]);
    bad |= wrong != 0;
  }
  for (int i = 0; i < num_arrays; i++)
    free(want[i]);
  return dh_finish_host(rank, bad, broken);
}

#define PB_MAIN(prepare, ...)                                                  \
  int main(int argc, char **argv) {                                            \
    const pb_array arrays[] = {__VA_ARGS__};                                   \
    return pb_main(argc, argv, prepare, reference, kernel, arrays,             \
                   (int)PB_DIM(arrays));                                       \
  }
