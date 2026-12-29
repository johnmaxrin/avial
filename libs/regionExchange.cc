// The communication of generated functions. After each level of tasks,
// dhir-to-mpi (emitRegionExchange in libs/mpiExchange.cc) calls these to pass
// on the regions the tasks wrote, to every node or only to node 0.
//
// A region is contiguous: `data` points to its first element, and an element
// takes `elemBytes` bytes. Where several nodes wrote a part each, their parts
// lie one after another in node order: `nodeCounts` has the number of elements
// of each of the `numNodes` nodes (0 for one that wrote none), and nodeToRank
// the rank that runs the node (from buildRankNodeMaps, which has checked that
// there is one rank per node).
//
// All but dhir_comm_check_contiguous and dhir_comm_send_rows are collective
// over MPI_COMM_WORLD. Every rank calls all of them in the same order, also one
// that wrote nothing.
#include "endJob.h"

#include <mpi.h>

#include <climits>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// `elements` as an MPI count or displacement, or the end of the job if it does
// not fit one.
int mpiCount(int64_t elements) {
  if (elements > INT_MAX) {
    fprintf(stderr,
            "error: a task output's region has %lld elements, more than an MPI "
            "count (int) holds\n",
            (long long)elements);
    endJob();
  }
  return (int)elements;
}

// An MPI datatype of `bytes` bytes, to move elements as they are.
class ElementType {
public:
  explicit ElementType(int64_t bytes) {
    switch (bytes) {
    case 1:
      type = MPI_BYTE;
      return;
    case 2:
      type = MPI_INT16_T;
      return;
    case 4:
      type = MPI_INT32_T;
      return;
    case 8:
      type = MPI_INT64_T;
      return;
    }
    MPI_Type_contiguous(mpiCount(bytes), MPI_BYTE, &type);
    MPI_Type_commit(&type);
    owned = true;
  }
  ~ElementType() {
    if (owned)
      MPI_Type_free(&type);
  }
  ElementType(const ElementType &) = delete;
  ElementType &operator=(const ElementType &) = delete;
  operator MPI_Datatype() const { return type; }

private:
  MPI_Datatype type;
  bool owned = false;
};

// Each rank's part of a region, as MPI's v-collectives take it.
struct RankParts {
  std::vector<int> counts, displs;

  RankParts(const int64_t *nodeCounts, const int32_t *nodeToRank,
            int32_t numNodes)
      : counts(numNodes), displs(numNodes) {
    int64_t offset = 0;
    for (int32_t node = 0; node < numNodes; node++) {
      int32_t rank = nodeToRank[node];
      counts[rank] = mpiCount(nodeCounts[node]);
      displs[rank] = mpiCount(offset);
      offset += nodeCounts[node];
    }
  }
};

} // namespace

// Gives every rank the whole region, each node's part from its rank.
extern "C" void dhir_comm_allgather(void *data, int64_t elemBytes,
                                    const int64_t *nodeCounts,
                                    const int32_t *nodeToRank,
                                    int32_t numNodes) {
  RankParts parts(nodeCounts, nodeToRank, numNodes);
  ElementType type(elemBytes);
  MPI_Allgatherv(MPI_IN_PLACE, 0, type, data, parts.counts.data(),
                 parts.displs.data(), type, MPI_COMM_WORLD);
}

// Gives node 0's rank the whole region.
extern "C" void dhir_comm_gather(void *data, int64_t elemBytes,
                                 const int64_t *nodeCounts,
                                 const int32_t *nodeToRank, int32_t numNodes) {
  RankParts parts(nodeCounts, nodeToRank, numNodes);
  ElementType type(elemBytes);
  int root = nodeToRank[0];
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  if (rank == root) {
    MPI_Gatherv(MPI_IN_PLACE, 0, type, data, parts.counts.data(),
                parts.displs.data(), type, root, MPI_COMM_WORLD);
    return;
  }
  const char *mine = (const char *)data + parts.displs[rank] * elemBytes;
  MPI_Gatherv(mine, parts.counts[rank], type, nullptr, nullptr, nullptr, type,
              root, MPI_COMM_WORLD);
}

// Gives every rank a region of `count` elements that one node wrote, from its
// rank `root`.
extern "C" void dhir_comm_bcast(void *data, int64_t elemBytes, int64_t count,
                                int32_t root) {
  ElementType type(elemBytes);
  MPI_Bcast(data, mpiCount(count), type, root, MPI_COMM_WORLD);
}

// Sends single rows of a buffer from node to node. A row has `rowElements`
// elements, and `data` points to row 0. Each of the `numMessages` messages is
// four numbers: the node that sends, the one that receives, the first row and
// the one after the last. A rank waits only for the nodes that it exchanges
// rows with, and for all of them at once, so that a chain of neighbours does
// not wait for each other in turn.
extern "C" void dhir_comm_send_rows(void *data, int64_t elemBytes,
                                    int64_t rowElements,
                                    const int64_t *messages,
                                    int32_t numMessages,
                                    const int32_t *nodeToRank) {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  ElementType type(elemBytes);
  std::vector<MPI_Request> requests;
  // Receive first, so that no message has to be buffered.
  for (bool sending : {false, true}) {
    for (int32_t i = 0; i < numMessages; i++) {
      const int64_t *message = messages + 4 * i;
      int from = nodeToRank[message[0]], to = nodeToRank[message[1]];
      if (rank != (sending ? from : to))
        continue;
      char *rows = (char *)data + message[2] * rowElements * elemBytes;
      int count = mpiCount((message[3] - message[2]) * rowElements);
      requests.emplace_back();
      if (sending)
        MPI_Isend(rows, count, type, to, 0, MPI_COMM_WORLD, &requests.back());
      else
        MPI_Irecv(rows, count, type, from, 0, MPI_COMM_WORLD, &requests.back());
    }
  }
  if (!requests.empty())
    MPI_Waitall((int)requests.size(), requests.data(), MPI_STATUSES_IGNORE);
}

// Ends the job unless `contiguous`: whether a region whose layout is only known
// at run time is contiguous. The functions above would send other elements than
// the region's.
extern "C" void dhir_comm_check_contiguous(int32_t contiguous) {
  if (contiguous)
    return;
  fprintf(stderr, "error: a task output's region is not contiguous in memory, "
                  "as MPI needs\n");
  endJob();
}
