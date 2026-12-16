#include "runtimeTopology.h"

#include <mpi.h>

#include <hwloc.h>
#include <sys/utsname.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct DiscoveredNode {
  char cpuArch[32];
  int gpuCount;
};

// The GPUs this process may use, out of the `hostGpus` hwloc found.
//
// DHIR_FAKE_GPU_COUNT, a testing override, replaces hwloc's count, so that a
// configuration with GPU nodes can run on a host without NVIDIA hardware (under
// the mock GPU runtime of tests/tools/mock_gpu). CUDA_VISIBLE_DEVICES, when
// set, limits the count to its number of comma-separated entries (empty means
// none), as the CUDA runtime does, so that `CUDA_VISIBLE_DEVICES=` makes a rank
// on a GPU host match a CPU node. Entries are counted, not checked against the
// devices, except that counting stops at a negative index: the CUDA runtime
// ignores an invalid entry and every one after it, and
// `CUDA_VISIBLE_DEVICES=-1` is the usual way to hide all GPUs.
static int visibleGpuCount(int hostGpus) {
  int count = hostGpus;
  if (const char *fake = getenv("DHIR_FAKE_GPU_COUNT")) {
    char *end = nullptr;
    errno = 0;
    long n = strtol(fake, &end, 10);
    if (*fake == '\0' || *end != '\0' || errno != 0 || n < 0 || n > 1024) {
      fprintf(stderr,
              "DHIR_FAKE_GPU_COUNT must be a non-negative integer, not "
              "\"%s\"\n",
              fake);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    count = (int)n;
  }
  if (const char *visible = getenv("CUDA_VISIBLE_DEVICES")) {
    int entries = 0;
    for (const char *p = visible; *p;) {
      const char *comma = strchr(p, ',');
      size_t len = comma ? (size_t)(comma - p) : strlen(p);
      if (*p == '-')
        break;
      entries += len > 0;
      p += len + (comma ? 1 : 0);
    }
    if (entries < count)
      count = entries;
  }
  return count;
}

static void discoverNode(DiscoveredNode *node) {
  struct utsname sysinfo;
  uname(&sysinfo);

  strncpy(node->cpuArch, sysinfo.machine, sizeof(node->cpuArch) - 1);
  node->cpuArch[sizeof(node->cpuArch) - 1] = '\0';

  hwloc_topology_t topology;
  hwloc_topology_init(&topology);
  hwloc_topology_set_io_types_filter(topology,
                                     HWLOC_TYPE_FILTER_KEEP_IMPORTANT);
  hwloc_topology_load(topology);

  int gpuCount = 0;
  hwloc_obj_t obj = nullptr;

  constexpr unsigned PCI_VENDOR_NVIDIA = 0x10de;

  while ((obj = hwloc_get_next_obj_by_type(topology, HWLOC_OBJ_PCI_DEVICE,
                                           obj)) != nullptr) {
    // todo: compute capability isn't verified here. assumes any nvidia gpu is
    // sm61 compatible. verify via CUDA driver API.
    if (obj->attr && obj->attr->pcidev.class_id >> 8 == 0x03 &&
        obj->attr->pcidev.vendor_id == PCI_VENDOR_NVIDIA) {
      gpuCount++;
    }
  }

  hwloc_topology_destroy(topology);
  node->gpuCount = visibleGpuCount(gpuCount);
}

static bool matchNode(const RuntimeNode &cfg, const DiscoveredNode &local) {
  if (strcmp(cfg.cpuArch, local.cpuArch) != 0)
    return false;
  if (cfg.gpuCount != local.gpuCount)
    return false;
  return true;
}

// The contents of a RuntimeTopology, which identify it.
struct TopologyKey {
  struct Node {
    std::string nodeId, cpuArch;
    int gpuCount;
    uint32_t costBits; // compared bitwise, so that even a NaN cost matches
  };
  std::vector<Node> nodes;
};

static uint32_t costBits(const RuntimeNode &node) {
  uint32_t bits;
  static_assert(sizeof bits == sizeof node.cost, "float is 32 bits");
  memcpy(&bits, &node.cost, sizeof bits);
  return bits;
}

static TopologyKey keyOf(const RuntimeTopology *topology) {
  TopologyKey key;
  key.nodes.reserve(topology->numNodes);
  for (int n = 0; n < topology->numNodes; n++) {
    const RuntimeNode &node = topology->nodes[n];
    key.nodes.push_back(
        {node.nodeId, node.cpuArch, node.gpuCount, costBits(node)});
  }
  return key;
}

// Whether `topology` has the contents `key` was made from. It is checked on
// every generated call, so it compares in place rather than building a key.
static bool sameContents(const TopologyKey &key,
                         const RuntimeTopology *topology) {
  if (key.nodes.size() != (size_t)topology->numNodes)
    return false;
  for (int n = 0; n < topology->numNodes; n++) {
    const RuntimeNode &node = topology->nodes[n];
    const TopologyKey::Node &k = key.nodes[n];
    if (k.gpuCount != node.gpuCount || k.costBits != costBits(node) ||
        k.nodeId != node.nodeId || k.cpuArch != node.cpuArch)
      return false;
  }
  return true;
}

struct RankMaps {
  TopologyKey key;
  std::vector<int> rankToNode, nodeToRank;
};

// Maps computed so far in this process, one per distinct topology, and the
// one served last (for dhir_runtime_rank_node).
static std::vector<RankMaps> cachedMaps;
static int lastMaps = -1;

static void computeRankNodeMaps(const RuntimeTopology *topology,
                                std::vector<int> &rankToNodeOut,
                                std::vector<int> &nodeToRankOut) {
  int worldRank, worldSize;
  MPI_Comm_rank(MPI_COMM_WORLD, &worldRank);
  MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

  if (worldSize != topology->numNodes) {
    printf("Number of ranks != number of nodes\n");
    MPI_Abort(MPI_COMM_WORLD, -1);
  }

  DiscoveredNode node;
  discoverNode(&node);

  std::vector<DiscoveredNode> rankHardware(worldSize);
  MPI_Gather(&node, sizeof(DiscoveredNode), MPI_BYTE, rankHardware.data(),
             sizeof(DiscoveredNode), MPI_BYTE, 0, MPI_COMM_WORLD);

  std::vector<int> rankToNode(worldSize, -1);
  std::vector<int> nodeToRank(topology->numNodes, -1);

  if (worldRank == 0) {
    for (int r = 0; r < worldSize; r++) {
      const auto &info = rankHardware[r];

      for (int n = 0; n < topology->numNodes; n++) {
        if (nodeToRank[n] != -1)
          continue;

        if (matchNode(topology->nodes[n], info)) {
          rankToNode[r] = n;
          nodeToRank[n] = r;
          break;
        }
      }

      if (rankToNode[r] == -1) {
        fprintf(stderr,
                "no node of the cluster config matches rank %d (%s, %d "
                "GPUs), or every node that does is taken by a lower rank; "
                "the GPU count honours CUDA_VISIBLE_DEVICES and "
                "DHIR_FAKE_GPU_COUNT\n",
                r, info.cpuArch, info.gpuCount);
        MPI_Abort(MPI_COMM_WORLD, -1);
      }
    }
  }

  MPI_Bcast(rankToNode.data(), worldSize, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Bcast(nodeToRank.data(), topology->numNodes, MPI_INT, 0, MPI_COMM_WORLD);

  rankToNodeOut = std::move(rankToNode);
  nodeToRankOut = std::move(nodeToRank);
}

// Called at the start of every generated function. The first call for a
// topology discovers the hardware and runs collectives over MPI_COMM_WORLD;
// later calls for a topology with the same contents return the cached maps
// without any MPI call. Whether to compute is collective, so it depends only on
// the topology's contents and the calls before it, which every rank of an SPMD
// program sees alike, never on addresses or timing.
extern "C" void buildRankNodeMaps(const RuntimeTopology *topology,
                                  int *rankToNodeMap, int *nodeToRankMap) {
  int found = -1;
  for (size_t i = 0; i < cachedMaps.size() && found < 0; i++)
    if (sameContents(cachedMaps[i].key, topology))
      found = (int)i;
  if (found < 0) {
    RankMaps m;
    computeRankNodeMaps(topology, m.rankToNode, m.nodeToRank);
    m.key = keyOf(topology);
    cachedMaps.push_back(std::move(m));
    found = (int)cachedMaps.size() - 1;
  }
  lastMaps = found;

  const RankMaps &maps = cachedMaps[found];
  for (size_t i = 0; i < maps.rankToNode.size(); i++)
    rankToNodeMap[i] = maps.rankToNode[i];
  for (size_t i = 0; i < maps.nodeToRank.size(); i++)
    nodeToRankMap[i] = maps.nodeToRank[i];
}

// For the profiler (libs/dhirProfile.c): the node `rank` runs on in the maps
// served last, as an index into the topology's nodes, with its id and GPU
// count; -1 if no maps were built yet or `rank` is out of range. *nodeId points
// into the cache: it is valid until the next buildRankNodeMaps call.
extern "C" int dhir_runtime_rank_node(int rank, const char **nodeId,
                                      int *gpuCount) {
  if (lastMaps < 0)
    return -1;
  const RankMaps &maps = cachedMaps[lastMaps];
  if (rank < 0 || (size_t)rank >= maps.rankToNode.size())
    return -1;
  int node = maps.rankToNode[rank];
  const TopologyKey::Node &info = maps.key.nodes[node];
  *nodeId = info.nodeId.c_str();
  *gpuCount = info.gpuCount;
  return node;
}
