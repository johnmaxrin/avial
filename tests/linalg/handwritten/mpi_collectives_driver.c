#include "driver_utils.h"
#include <stdint.h>

// Rank-1 memref descriptor of element type T: allocated and aligned pointers,
// offset, size, stride.
#define MR1X(T) T *, T *, int64_t, int64_t, int64_t
// i1 memrefs hold one byte per element; uint8_t avoids reading non-0/1 bytes
// through a C bool.
void mpi_collectives(MR1X(float), MR1X(float), MR1X(int32_t), MR1X(uint8_t),
                     MR1X(float), MR1X(float), MR1X(uint16_t), MR1X(uint16_t),
                     MR1X(int64_t), MR1X(int64_t), MR1X(int32_t), MR1X(int32_t),
                     MR1X(int32_t), MR1X(int32_t), MR1X(int32_t), MR1X(int32_t),
                     MR1X(int32_t), MR1X(int32_t));

static int rank;

// Every value checked here is an integer below 2^53 or an exact f32, so it
// compares exactly as a double.
static void check(const char *what, int i, double got, double want, int *bad) {
  if (got == want)
    return;
  if (*bad < 10)
    fprintf(stderr, "rank %d: %s[%d]: got %.17g want %.17g\n", rank, what, i,
            got, want);
  (*bad)++;
}

// Arbitrary f16 bit patterns that use both bytes, and index values that need
// more than 32 bits, so a transfer of the wrong width shows up.
static uint16_t half_bits(int r, int i) {
  return (uint16_t)(0x3c00 + 16 * r + i);
}
static int64_t index_value(int r, int i) {
  return ((int64_t)1 << 40) * (r + 1) + i;
}
// Inputs on which every predefined reduction gives a different result.
static int32_t op_input(int r, int i) { return (r * 5 + i * 3) % 7 - 1; }

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 4) {
    fprintf(stderr, "run with 4 ranks\n");
    MPI_Abort(MPI_COMM_WORLD, 2);
  }

  float fin[8], fout[8] = {0}, part[2], all[8] = {0};
  int32_t imax[8];
  uint8_t flags[8];
  uint16_t hsend[4], hrecv[4] = {0};
  int64_t xsend[4], xrecv[4] = {0};
  int32_t ops_in[4], omin[4], oprod[4], oland[4], oband[4], obor[4], olxor[4],
      obxor[4];
  for (int i = 0; i < 8; i++) {
    fin[i] = rank + 0.5f * i;
    imax[i] = (rank == i % 4) ? 100 + i : -i;
    // Element i is set on ranks 0 .. i%4 - 1: no rank, or 1, 2 or 3 ranks.
    // LOR gives 1 wherever any rank set it; SUM or XOR would differ.
    flags[i] = rank < i % 4;
  }
  part[0] = 10.0f * rank;
  part[1] = 10.0f * rank + 1;
  for (int i = 0; i < 4; i++) {
    hsend[i] = half_bits(rank, i);
    xsend[i] = index_value(rank, i);
    ops_in[i] = op_input(rank, i);
  }

  mpi_collectives(MR1(fin, 8), MR1(fout, 8), MR1(imax, 8), MR1(flags, 8),
                  MR1(part, 2), MR1(all, 8), MR1(hsend, 4), MR1(hrecv, 4),
                  MR1(xsend, 4), MR1(xrecv, 4), MR1(ops_in, 4), MR1(omin, 4),
                  MR1(oprod, 4), MR1(oland, 4), MR1(oband, 4), MR1(obor, 4),
                  MR1(olxor, 4), MR1(obxor, 4));

  int bad = 0, prev = (rank + size - 1) % size;
  for (int i = 0; i < 8; i++) {
    // sum over ranks r of (r + 0.5 i) = 6 + 2 i for 4 ranks; exact in f32
    check("allreduce sum f32", i, fout[i], 6.0f + 2.0f * i, &bad);
    check("allreduce max i32 (in place)", i, imax[i], 100 + i, &bad);
    check("allreduce lor i1 (in place)", i, flags[i], i % 4 != 0, &bad);
    check("allgather f32", i, all[i], 10.0f * (i / 2) + (i % 2), &bad);
  }
  // Rank r receives block r of the summed fin: elements 2r and 2r+1.
  for (int j = 0; j < 2; j++)
    check("reduce_scatter_block sum f32", j, part[j],
          6.0f + 2.0f * (2 * rank + j), &bad);
  for (int i = 0; i < 4; i++) {
    check("send/recv f16", i, hrecv[i], half_bits(prev, i), &bad);
    check("send/recv index", i, xrecv[i], index_value(prev, i), &bad);
  }
  for (int i = 0; i < 4; i++) {
    int32_t min = op_input(0, i), prod = 1, land = 1, band = -1, bor = 0,
            lxor = 0, bxor = 0;
    for (int r = 0; r < size; r++) {
      int32_t v = op_input(r, i);
      min = v < min ? v : min;
      prod *= v;
      land = land && v;
      band &= v;
      bor |= v;
      lxor = lxor != (v != 0);
      bxor ^= v;
    }
    check("allreduce min i32", i, omin[i], min, &bad);
    check("allreduce prod i32", i, oprod[i], prod, &bad);
    check("allreduce land i32", i, oland[i], land, &bad);
    check("allreduce band i32", i, oband[i], band, &bad);
    check("allreduce bor i32", i, obor[i], bor, &bad);
    check("allreduce lxor i32", i, olxor[i], lxor, &bad);
    check("allreduce bxor i32", i, obxor[i], bxor, &bad);
  }
  return dh_finish(rank, bad);
}
