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
void dhir_comm_send_rows(void *, int64_t, int64_t, const int64_t *, int32_t,
                         const int32_t *);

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

// Nodes 0 to 2 own rows 0-3, 4 and 5-6. Each sends the others rows it owns: one
// message in each direction between neighbours, one of two rows, and one that
// passes over node 1, whose only row is less than node 0 needs.
static const int64_t messages[][4] = {
    {0, 1, 2, 4}, {1, 0, 4, 5}, {1, 2, 4, 5}, {2, 0, 5, 6}, {2, 1, 5, 6}};
enum { MESSAGES = sizeof messages / sizeof messages[0] };

// The wrong bytes on this rank after the exchange: every row must have its
// owner's contents if this node owns it or was sent it, and 255 otherwise.
static int sendRows(int64_t elemBytes, int64_t rowElements, int rank) {
  unsigned char data[ELEMENTS * 16 * 3];
  int64_t rowBytes = elemBytes * rowElements;
  int has[ELEMENTS] = {0}, wrong = 0;
  int64_t row = 0;
  for (int node = 0; node < NODES; node++)
    for (int64_t end = row + nodeCounts[0][node]; row < end; row++)
      has[row] = nodeToRank[node] == rank;
  for (int64_t i = 0; i < ELEMENTS * rowBytes; i++)
    data[i] = has[i / rowBytes] ? written(i) : 255;
  dhir_comm_send_rows(data, elemBytes, rowElements, messages[0], MESSAGES,
                      nodeToRank);
  for (int m = 0; m < MESSAGES; m++)
    if (nodeToRank[messages[m][1]] == rank)
      for (int64_t r = messages[m][2]; r < messages[m][3]; r++)
        has[r] = 1;
  for (int64_t i = 0; i < ELEMENTS * rowBytes; i++)
    wrong += data[i] != (has[i / rowBytes] ? written(i) : 255);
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
    wrong += sendRows(elemBytes, 1, rank);
    wrong += sendRows(elemBytes, 3, rank);
  }
  dhir_comm_send_rows(NULL, 4, 1, NULL, 0, nodeToRank);
  MPI_Reduce(&wrong, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0)
    printf("%d wrong bytes\n", total);
  MPI_Finalize();
  return 0;
}
