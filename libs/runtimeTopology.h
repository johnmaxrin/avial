#ifndef RUNTIMETOPOLOGY_H
#define RUNTIMETOPOLOGY_H

// What one rank runs: a node, or one GPU of a node with several.
struct RuntimeNode {
  const char *nodeId;
  const char *cpuArch;
  int gpuCount; // All of the node's GPUs, which every rank there sees
  float cost;
};

struct RuntimeTopology {
  int numNodes;
  RuntimeNode *nodes;
};

#endif
