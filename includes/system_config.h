#pragma once
#include <cstdint>
#include <map>
#include <variant>
#include <string>
#include <vector>

// A cluster topology read from a system config JSON (see tests/configs) by
// parseSystemConfig (libs/clusterConfig.cc), which validates every field it
// fills.

struct GPUInfo {
  int id;
  std::string arch;
  // The config may also give a GPU's "model"; nothing uses it.
};

// Validated optional measurements keyed by canonical report field.
using Profile = std::map<std::string, std::variant<double, int64_t, bool>>;

struct NodeInfo {
  std::string cpu_arch;
  std::vector<GPUInfo> gpus;
  float cost;
  Profile profile, network;
};

// The config's cluster.world_size must equal node_ids.size(): it counts nodes,
// not MPI ranks, of which a node with several GPUs has one for each.
struct ClusterInfo {
  std::vector<std::string> node_ids;
};

struct SystemTopology {
  ClusterInfo cluster;
  Profile machine, network;
  std::map<std::string, NodeInfo> nodes;
};
