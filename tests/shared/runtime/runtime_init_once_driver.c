// The runtime builds the rank/node maps once per topology (its contents, not
// its address) and serves later calls from a cache, without MPI calls.
#include "driver_utils.h"
enum { M = 7, K = 5, N = 6, NODES = 4 };
void matmul_odd(MR2_T, MR2_T, MR2_T);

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

static int call_and_check(const float *A, const float *B, const float *want,
                          int rank) {
  float C[M * N] = {0};
  matmul_odd(MR2(A, M, K), MR2(B, K, N), MR2(C, M, N));
  return rank == 0 ? dh_compare(C, want, M * N, 0.0f, 0.0f) : 0;
}

// Builds the maps for `topo` and checks that rank r runs on node r (the nodes
// are identical, so the runtime assigns them in rank order).
static int maps(const RuntimeTopology *topo) {
  int rankToNode[NODES], nodeToRank[NODES], bad = 0;
  buildRankNodeMaps(topo, rankToNode, nodeToRank);
  for (int i = 0; i < NODES; i++)
    bad += rankToNode[i] != i || nodeToRank[i] != i;
  return bad;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  float A[M * K], B[K * N], want[M * N] = {0};
  dh_pattern(A, M * K, 7, 11);
  dh_pattern(B, K * N, 5, 13);
  dh_matmul_ref(A, B, want, M, K, N);

  int bad = 0;
  for (int i = 0; i < 3; i++)
    bad += call_and_check(A, B, want, rank);
  if (dhir_prof_report) // null without the profiler (--profile)
    dhir_prof_report();

  // A topology unlike the kernel's (cost 2.5), an equal copy at another
  // address, one that differs only in a cost, then the first again.
  RuntimeNode a[NODES] = {{"node0", "x86_64", 0, 2.5f},
                          {"node1", "x86_64", 0, 2.5f},
                          {"node2", "x86_64", 0, 2.5f},
                          {"node3", "x86_64", 0, 2.5f}};
  RuntimeNode a2[NODES], b[NODES];
  memcpy(a2, a, sizeof a);
  memcpy(b, a, sizeof a);
  b[3].cost = 3.5f;
  RuntimeTopology ta = {NODES, a}, ta2 = {NODES, a2}, tb = {NODES, b};
  bad += maps(&ta);                        // computed
  bad += maps(&ta2);                       // cached: same contents
  bad += maps(&tb);                        // computed: a cost differs
  bad += maps(&ta);                        // cached
  bad += call_and_check(A, B, want, rank); // the kernel's: still cached
  if (dhir_prof_report)
    dhir_prof_report();
  return dh_finish(rank, bad);
}
