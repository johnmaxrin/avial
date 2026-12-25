#include "driver_utils.h"

#define I32_R1 int32_t *, int32_t *, int64_t, int64_t, int64_t
extern void advanced(I32_R1, I32_R1);
extern void nested(I32_R1, I32_R1, int64_t);

// All CPU nodes on the test host have identical hardware. Supply a reversed
// map for the threaded run so logical node zero is the last MPI rank.
static int reverse, size, mapped, root;
void buildRankNodeMaps(const void *topology, int *rankToNode, int *nodeToRank) {
  (void)topology;
  for (int i = 0; i < size; ++i)
    rankToNode[i] = nodeToRank[i] = reverse ? size - 1 - i : i;
  mapped = 1;
}

// Check the live transfer on the remote worker before MPI touches the data.
// A duplicated serial copy could otherwise satisfy the numerical check alone.
static int32_t *expected;
static int observed;
int MPI_Send(const void *buf, int count, MPI_Datatype type, int dest, int tag,
             MPI_Comm comm) {
  if (expected && buf == expected && dest == root) {
    int bytes;
    PMPI_Type_size(type, &bytes);
    if (count * bytes == 4 * sizeof(*expected) && expected[0] == 5 &&
        expected[1] == 6 && expected[2] == 7 && expected[3] == 8)
      ++observed;
  }
  return PMPI_Send(buf, count, type, dest, tag, comm);
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, bad = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  reverse = argc > 1 && strcmp(argv[1], "reverse") == 0;
  root = reverse ? size - 1 : 0;
  int32_t a[8], b[12];
  for (int i = 0; i < 8; ++i)
    a[i] = i + 1;
  for (int origin = 0; origin <= 3; ++origin) {
    for (int i = 0; i < 12; ++i)
      b[i] = -10 - i;
    if (origin) {
      nested(MR1(a, 3), MR1(b, 12), origin);
    } else {
      if (size == 2 && rank != root)
        expected = b + 6;
      advanced(MR1(a, 8), MR1(b, 12));
      if (expected && observed != 1) {
        fprintf(stderr, "rank %d sent b[6:10] %d times, expected once\n", rank,
                observed);
        bad = 1;
      }
      expected = NULL;
    }
    if (rank == root) {
      int offset = origin ? 1 + origin : 2;
      int stride = origin ? 3 : 1, count = origin ? 3 : 8;
      for (int i = 0; i < 12; ++i) {
        int j = i - offset;
        int written = j >= 0 && j % stride == 0 && j / stride < count;
        int want = written ? 1 + j / stride : -10 - i;
        if (b[i] != want) {
          fprintf(stderr, "origin %d b[%d] got %d want %d\n", origin, i, b[i],
                  want);
          bad = 1;
        }
      }
    }
  }
  return dh_finish(rank, bad || !mapped);
}
