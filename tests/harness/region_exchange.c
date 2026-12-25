// See region_exchange.test.
#include <mpi.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

void dhir_comm_allgather(void *, int64_t, const int64_t *, const int32_t *,
                         int32_t);
void dhir_comm_gather(void *, int64_t, const int64_t *, const int32_t *,
                      int32_t);
void dhir_comm_bcast(void *, int64_t, int64_t, int32_t);
void dhir_comm_check_contiguous(int32_t);

enum { NODES = 3, ELEMENTS = 7 };
static const int32_t nodeToRank[NODES] = {2, 0, 1};
static const int64_t nodeCounts[2][NODES] = {{4, 1, 2}, {3, 0, 4}};

// Byte i of the region as its writer has it.
static unsigned char written(int64_t i) { return (unsigned char)(i * 7 + 1); }

// Fills `data` with rank's part of the region, and 255 elsewhere.
static void fill(unsigned char *data, int64_t elemBytes, const int64_t *counts,
                 int rank) {
  int64_t i = 0;
  for (int node = 0; node < NODES; node++)
    for (int64_t end = i + counts[node] * elemBytes; i < end; i++)
      data[i] = nodeToRank[node] == rank ? written(i) : 255;
}

static int wrongBytes(const unsigned char *data, int64_t bytes) {
  int wrong = 0;
  for (int64_t i = 0; i < bytes; i++)
    wrong += data[i] != written(i);
  return wrong;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, wrong = 0, total = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const char *mode = argc > 1 ? argv[1] : "";
  if (!strcmp(mode, "strided"))
    dhir_comm_check_contiguous(0);
  if (!strcmp(mode, "huge"))
    dhir_comm_bcast(NULL, 1, (int64_t)1 << 32, 0);

  dhir_comm_check_contiguous(1);
  for (int64_t elemBytes = 1; elemBytes <= 16; elemBytes *= 2) {
    unsigned char data[ELEMENTS * 16];
    int64_t bytes = ELEMENTS * elemBytes;
    for (int c = 0; c < 2; c++) {
      fill(data, elemBytes, nodeCounts[c], rank);
      dhir_comm_allgather(data, elemBytes, nodeCounts[c], nodeToRank, NODES);
      wrong += wrongBytes(data, bytes);

      fill(data, elemBytes, nodeCounts[c], rank);
      dhir_comm_gather(data, elemBytes, nodeCounts[c], nodeToRank, NODES);
      if (rank == nodeToRank[0])
        wrong += wrongBytes(data, bytes);
    }
    for (int64_t i = 0; i < bytes; i++)
      data[i] = rank == 1 ? written(i) : 255;
    dhir_comm_bcast(data, elemBytes, ELEMENTS, 1);
    wrong += wrongBytes(data, bytes);
  }
  MPI_Reduce(&wrong, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0)
    printf("%d wrong bytes\n", total);
  MPI_Finalize();
  return 0;
}
