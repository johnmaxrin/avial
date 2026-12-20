#include "runtimeTopology.h"

#include <mpi.h>

#include <hwloc.h>
#include <sys/utsname.h>

#include <cctype>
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

// The number of devices CUDA_VISIBLE_DEVICES (`visible`) makes visible out of
// `devices`. As the CUDA runtime does, entries count up to the first invalid
// one: an entry is valid if, with surrounding blanks removed, it is an index
// below `devices` or a GPU-/MIG- UUID (which cannot be checked here), and it
// is not a repeat of an earlier entry. So an empty value, "-1", "NoDevFiles"
// (SLURM's placeholder) or an index past the host's GPUs hide every GPU, and
// "0,,1" shows only GPU 0.
static int countVisibleDevices(const char *visible, int devices) {
  std::vector<std::string> seen;
  for (const char *p = visible;; p++) {
    const char *end = strchr(p, ',');
    if (!end)
      end = p + strlen(p);
    const char *first = p, *last = end;
    while (first < last && isspace((unsigned char)*first))
      first++;
    while (last > first && isspace((unsigned char)last[-1]))
      last--;
    std::string entry(first, last);
    bool valid = false;
    if (!entry.empty() &&
        entry.find_first_not_of("0123456789") == std::string::npos) {
      // An index, in canonical form so that "01" repeats "1".
      size_t digits = entry.find_first_not_of('0');
      entry = digits == std::string::npos ? "0" : entry.substr(digits);
      valid = entry.size() <= 9 && atoi(entry.c_str()) < devices;
    } else if (entry.size() > 4 && (entry.compare(0, 4, "GPU-") == 0 ||
                                    entry.compare(0, 4, "MIG-") == 0)) {
      valid = true;
    }
    for (const std::string &earlier : seen)
      valid = valid && earlier != entry;
    if (!valid)
      break;
    seen.push_back(entry);
    if (*end == '\0')
      break;
    p = end;
  }
  return (int)seen.size();
}

// The GPUs this process may use, out of the `hostGpus` hwloc found.
//
// DHIR_FAKE_GPU_COUNT, a testing override, replaces hwloc's count, so that a
// configuration with GPU nodes can run on a host without NVIDIA hardware (under
// the mock GPU runtime of tests/tools/mock_gpu). CUDA_VISIBLE_DEVICES, when
// set, limits the count to the devices it makes visible (countVisibleDevices),
// so that `CUDA_VISIBLE_DEVICES=` makes a rank on a GPU host match a CPU node.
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
    int entries = countVisibleDevices(visible, count);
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

  // Every rank sees the mismatch; rank 0 alone reports it and aborts, so the
  // message is printed once and is not lost to another rank's abort.
  if (worldSize != topology->numNodes) {
    if (worldRank == 0) {
      fprintf(stderr,
              "dhir: %d MPI ranks, but the cluster config has %d nodes: run "
              "one rank per node\n",
              worldSize, topology->numNodes);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Barrier(MPI_COMM_WORLD); // until rank 0's abort ends the job
    MPI_Abort(MPI_COMM_WORLD, 1);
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
        MPI_Abort(MPI_COMM_WORLD, 1);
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
