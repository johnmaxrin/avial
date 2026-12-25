// buildRankNodeMaps with a mock hwloc_topology_load, which takes precedence
// over the library's. Run with 1 rank and DHIR_FAKE_GPU_COUNT=0, as the host
// may have GPUs.
//   fail: the load fails, as on a host where hwloc cannot read the hardware;
//   threads: eight threads ask for the maps of one topology at once; prints how
//     many times the hardware was discovered;
//   gpus XML NODES DEVICES...: on the host that XML describes, NODES nodes of
//     two GPUs, one rank per GPU, rank r with the r-th DEVICES as its
//     CUDA_VISIBLE_DEVICES ("unset": without it): each prints the GPU it is
//     given.
// MPI_Abort does nothing here, as MPICH's may return: the runtime has to end
// the process itself.
#define _GNU_SOURCE // RTLD_NEXT
#include <dlfcn.h>
#include <errno.h>
#include <hwloc.h>
#include <mpi.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <unistd.h>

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

static atomic_int loads;
static int mock, fail; // Open MPI may use hwloc too, in MPI_Init: not mocked

int hwloc_topology_load(hwloc_topology_t topology) {
  int (*real)(hwloc_topology_t) =
      (int (*)(hwloc_topology_t))dlsym(RTLD_NEXT, "hwloc_topology_load");
  if (!mock)
    return real(topology);
  atomic_fetch_add(&loads, 1);
  if (fail) {
    errno = ENOSYS;
    return -1;
  }
  usleep(50000); // so that the threads overlap
  return real(topology);
}

int MPI_Abort(MPI_Comm comm, int code) {
  (void)comm;
  (void)code;
  return MPI_SUCCESS;
}

// libdhir_gpu's.
static int rank;
int dhir_gpu_use_device(int device) {
  printf("rank %d: GPU %d\n", rank, device);
  return 1;
}

static struct utsname host;
static RuntimeNode node = {"node0", host.machine, 0, 1.0f};
static RuntimeTopology topology = {1, &node};
static atomic_int bad;
static pthread_barrier_t start;

static void build(void) {
  int rankToNode = -1, nodeToRank = -1;
  buildRankNodeMaps(&topology, &rankToNode, &nodeToRank);
  if (rankToNode != 0 || nodeToRank != 0)
    atomic_fetch_add(&bad, 1);
}

static void *worker(void *arg) {
  (void)arg;
  pthread_barrier_wait(&start);
  build();
  return NULL;
}

static void assignGpus(char **argv) {
  // For the runtime's call of hwloc, not for MPI's.
  setenv("HWLOC_XMLFILE", argv[2], 1);
  int devices = 2 * atoi(argv[3]);
  if (strcmp(argv[4 + rank], "unset"))
    setenv("CUDA_VISIBLE_DEVICES", argv[4 + rank], 1);
  else
    unsetenv("CUDA_VISIBLE_DEVICES");
  RuntimeNode nodes[8];
  for (int i = 0; i < devices; i++)
    nodes[i] = (RuntimeNode){"gpu", host.machine, 2, 1.0f};
  RuntimeTopology gpus = {devices, nodes};
  int rankToNode[8], nodeToRank[8];
  buildRankNodeMaps(&gpus, rankToNode, nodeToRank);
}

int main(int argc, char **argv) {
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
  mock = 1;
  uname(&host);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (argc > 4 && !strcmp(argv[1], "gpus")) {
    assignGpus(argv);
    MPI_Finalize();
    return 0;
  }
  fail = argc > 1 && strcmp(argv[1], "fail") == 0;
  if (fail) {
    build();
    printf("matched a node without knowing the GPU count\n");
  } else {
    pthread_barrier_init(&start, NULL, 8);
    pthread_t threads[8];
    for (int i = 0; i < 8; i++)
      pthread_create(&threads[i], NULL, worker, NULL);
    for (int i = 0; i < 8; i++)
      pthread_join(threads[i], NULL);
    printf("%d discoveries, %d wrong maps\n", loads, bad);
  }
  MPI_Finalize();
  return 0;
}
