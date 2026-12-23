// Driver for mpi_buffer_checks.mlir, 2 ranks; rank 0 sends, rank 1 receives.
//   (no argument): row 2 of an 8x8 matrix, as a view with a dynamic stride of
//                  1, and a 4x8 byte buffer; both must arrive.
//                  Then rows 4-7 of the matrix, all 8 columns, as a view
//                  with static strides and a dynamic number of columns.
//   column:        column 2 of the matrix (stride 8): the send must abort.
//   narrow:        the first 3 columns of rows 0-3 of the matrix, as that
//                  view: the send must abort.
//   huge:          a 65537 x 65536 byte buffer over 65536 real bytes: both
//                  sides must abort before MPI is called. Truncated to an int,
//                  the count would be 65536, which the real bytes hold, so a
//                  missing check shows as a run that succeeds.
#include "driver_utils.h"
#include <string.h>

#define VIEW(p, off, n, stride)                                                \
  (p), (p), (int64_t)(off), (int64_t)(n), (int64_t)(stride)
#define BYTES(p, r, c)                                                         \
  (p), (p), (int64_t)0, (int64_t)(r), (int64_t)(c), (int64_t)(c), (int64_t)1
void send_view(float *, float *, int64_t, int64_t, int64_t, int32_t);
#define COLUMNS(p, off, n)                                                     \
  (p), (p), (int64_t)(off), (int64_t)4, (int64_t)(n), (int64_t)8, (int64_t)1
void send_columns(float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t,
                  int32_t);
void recv_tagged(float *, float *, int64_t, int64_t, int64_t, int32_t);
void recv_floats(float *, float *, int64_t, int64_t, int64_t, int32_t);
void send_bytes(int8_t *, int8_t *, int64_t, int64_t, int64_t, int64_t, int64_t,
                int32_t);
void recv_bytes(int8_t *, int8_t *, int64_t, int64_t, int64_t, int64_t, int64_t,
                int32_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const char *mode = argc > 1 ? argv[1] : "";
  float m[64], got[8], block[32];
  static int8_t bytes[65536];
  for (int i = 0; i < 64; i++)
    m[i] = (float)i;
  memset(got, 0, sizeof got);
  memset(block, 0, sizeof block);
  int bad = 0;

  if (strcmp(mode, "column") == 0) {
    if (rank == 0)
      send_view(VIEW(m, 2, 8, 8), 1);
    else
      recv_floats(got, got, 0, 8, 1, 0);
    printf("rank %d: the column transfer returned\n", rank);
  } else if (strcmp(mode, "narrow") == 0) {
    if (rank == 0)
      send_columns(COLUMNS(m, 0, 3), 1);
    else
      recv_tagged(block, block, 0, 12, 1, 0);
    printf("rank %d: the 4x3 block transfer returned\n", rank);
  } else if (strcmp(mode, "huge") == 0) {
    if (rank == 0)
      send_bytes(BYTES(bytes, 65537, 65536), 1);
    else
      recv_bytes(BYTES(bytes, 65537, 65536), 0);
    printf("rank %d: the 2^32 + 65536 byte transfer returned\n", rank);
  } else {
    if (rank == 0) {
      send_view(VIEW(m, 16, 8, 1), 1);
      for (int i = 0; i < 32; i++)
        bytes[i] = (int8_t)(i + 1);
      send_bytes(BYTES(bytes, 4, 8), 1);
      send_columns(COLUMNS(m, 32, 8), 1);
    } else {
      recv_floats(got, got, 0, 8, 1, 0);
      recv_bytes(BYTES(bytes, 4, 8), 0);
      recv_tagged(block, block, 0, 32, 1, 0);
      for (int i = 0; i < 32; i++)
        bad |= block[i] != (float)(32 + i);
      for (int i = 0; i < 8; i++)
        bad |= got[i] != (float)(16 + i);
      for (int i = 0; i < 32; i++)
        bad |= bytes[i] != (int8_t)(i + 1);
    }
  }
  return dh_finish(rank, bad);
}
