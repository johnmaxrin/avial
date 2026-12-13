#pragma once
#include <map>
#include <string>
#include <vector>

// A cluster topology read from a system config JSON (see tests/configs) by
// parseSystemConfig (libs/utils.cc), which validates every field it fills.

struct GPUInfo {
  int id;
  std::string arch;
  std::string model;
};

struct NodeInfo {
  std::string cpu_arch;
  std::vector<GPUInfo> gpus;
  float cost;
};

struct ClusterInfo {
  int world_size;
  std::vector<std::string> node_ids;
};

struct SystemTopology {
  ClusterInfo cluster;
  std::map<std::string, NodeInfo> nodes;
};
