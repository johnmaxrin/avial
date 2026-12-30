// The runtime's GPU count, which buildRankNodeMaps matches against each node's
// gpu_count: DHIR_FAKE_GPU_COUNT replaces what hwloc finds, and
// CUDA_VISIBLE_DEVICES, when set, limits it to the devices it makes visible
// (empty means none; counting stops at an invalid entry, see
// runtime_visible_devices_driver.c). Each rank sets its own
// variables before a topology is first seen, as
// `mpirun -x CUDA_VISIBLE_DEVICES=0 ... : -x CUDA_VISIBLE_DEVICES=` would. Run
// with 2 ranks.
//
// With an argument, the driver instead builds the maps once for a 1-GPU and a
// 0-GPU node, with every rank's variables as the environment gives them, so a
// test can check the run-time error for a GPU count nothing matches.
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

static char arch[65];

static void env(const char *name, const char *value) {
  if (value)
    setenv(name, value, 1);
  else
    unsetenv(name);
}

// Builds the maps for nodes with GPU counts g0 and g1 (cost tells topologies
// apart, so each is computed rather than served from the cache) and checks
// that rank r runs on node want[r].
static int check(int rank, const char *what, int g0, int g1, float cost,
                 const int want[2]) {
  RuntimeNode nodes[2] = {{"node0", arch, g0, cost}, {"node1", arch, g1, cost}};
  RuntimeTopology topo = {2, nodes};
  int rankToNode[2], nodeToRank[2];
  buildRankNodeMaps(&topo, rankToNode, nodeToRank);
  int bad = rankToNode[0] != want[0] || rankToNode[1] != want[1];
  if (bad && rank == 0)
    fprintf(stderr, "%s: ranks on nodes %d,%d, expected %d,%d\n", what,
            rankToNode[0], rankToNode[1], want[0], want[1]);
  if (dh_is_result_root(rank) != (want[rank] == 0)) {
    fprintf(stderr, "%s: rank %d selected the wrong result root\n", what, rank);
    bad = 1;
  }
  return bad;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  struct utsname u;
  uname(&u);
  snprintf(arch, sizeof arch, "%s", u.machine);

  if (argc > 1) {
    const int want[2] = {0, 1};
    return dh_finish(rank, check(rank, "env", 1, 0, 1.0f, want));
  }

  // A local model has no rank map. Its driver checks on rank zero.
  int bad = dh_is_result_root(rank) != (rank == 0);
  const int inOrder[2] = {0, 1}, swapped[2] = {1, 0};

  // A GPU rank next to a CPU rank on a host with one GPU.
  env("DHIR_FAKE_GPU_COUNT", "1");
  env("CUDA_VISIBLE_DEVICES", rank == 0 ? "0" : "");
  bad += check(rank, "gpu+cpu", 1, 0, 1.0f, inOrder);
  bad += check(rank, "cpu+gpu", 0, 1, 2.0f, swapped);

  // Valid entries are counted (a UUID cannot be checked, so it counts), but
  // never above the host's GPUs.
  env("DHIR_FAKE_GPU_COUNT", "2");
  env("CUDA_VISIBLE_DEVICES", rank == 0 ? "1,0" : "GPU-1234abcd");
  bad += check(rank, "two and one entries", 2, 1, 3.0f, inOrder);
  env("DHIR_FAKE_GPU_COUNT", "1");
  env("CUDA_VISIBLE_DEVICES", rank == 0 ? "0,1,2" : "");
  bad += check(rank, "more entries than GPUs", 1, 0, 4.0f, inOrder);

  // Counting stops at a negative index, as the CUDA runtime's does: -1 hides
  // every GPU.
  env("DHIR_FAKE_GPU_COUNT", "2");
  env("CUDA_VISIBLE_DEVICES", rank == 0 ? "0,-1,1" : "-1");
  bad += check(rank, "negative index", 1, 0, 6.0f, inOrder);

  // Without CUDA_VISIBLE_DEVICES, the fake count is the count.
  env("DHIR_FAKE_GPU_COUNT", rank == 0 ? "0" : "3");
  env("CUDA_VISIBLE_DEVICES", NULL);
  bad += check(rank, "fake counts", 3, 0, 5.0f, swapped);

  return dh_finish(rank, bad);
}
