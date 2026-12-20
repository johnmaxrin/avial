// How CUDA_VISIBLE_DEVICES limits the runtime's GPU count, which
// buildRankNodeMaps matches against each node's gpu_count: as the CUDA runtime
// does, entries count up to the first invalid one (empty, not an index below
// the host's GPUs or a GPU-/MIG- UUID, or a repeat). Run with 2 ranks. For
// each value, rank 0 (4 host GPUs, faked) must match a node with the expected
// count; rank 1 matches a node with a count of its own, so a wrong count on
// rank 0 matches no node and the runtime aborts, naming rank 0's count.
#include "driver_utils.h"
#include <sys/utsname.h>

// Mirrors libs/runtimeTopology.h.
typedef struct {
  const char *nodeId;
  const char *cpuArch;
  int gpuCount;
  float cost;
} RuntimeNode;
typedef struct {
  int numNodes;
  RuntimeNode *nodes;
} RuntimeTopology;
void buildRankNodeMaps(const RuntimeTopology *, int *, int *);

static const struct {
  const char *visible;
  int count;
} kCases[] = {
    {"0,1", 2},
    {"0,,1", 1},
    {",0", 0},
    {"0, 1", 2},
    {" 2 , 3 ", 2},
    {"-1", 0},
    {" -1", 0},
    {"0,-1,1", 1},
    {"NoDevFiles", 0},
    {"7", 0},
    {"3,4", 1},
    {"0,0", 1},
    {"1,01", 1},
    {"GPU-8a1b2c3d", 1},
    {"MIG-1,GPU-2", 2},
    {"GPU-", 0},
    {"", 0},
    {"0,1,", 2},
};

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  struct utsname u;
  uname(&u);
  char arch[65];
  snprintf(arch, sizeof arch, "%s", u.machine);

  int bad = 0;
  for (int i = 0; i < (int)(sizeof kCases / sizeof kCases[0]); i++) {
    // Each rank sets its variables before the topology is first seen; a new
    // cost makes each case a new topology rather than a cached one.
    char rank1Count[16];
    snprintf(rank1Count, sizeof rank1Count, "%d", 100 + i);
    if (rank == 0) {
      setenv("DHIR_FAKE_GPU_COUNT", "4", 1);
      setenv("CUDA_VISIBLE_DEVICES", kCases[i].visible, 1);
      fprintf(stderr, "CUDA_VISIBLE_DEVICES=\"%s\": expecting %d GPUs\n",
              kCases[i].visible, kCases[i].count);
    } else {
      setenv("DHIR_FAKE_GPU_COUNT", rank1Count, 1);
      unsetenv("CUDA_VISIBLE_DEVICES");
    }
    RuntimeNode nodes[2] = {{"node0", arch, kCases[i].count, (float)i},
                            {"node1", arch, 100 + i, (float)i}};
    RuntimeTopology topo = {2, nodes};
    int rankToNode[2], nodeToRank[2];
    buildRankNodeMaps(&topo, rankToNode, nodeToRank);
    bad |= rankToNode[0] != 0 || rankToNode[1] != 1;
  }
  return dh_finish(rank, bad);
}
