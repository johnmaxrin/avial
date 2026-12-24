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
// All but dhir_comm_check_contiguous are collective over MPI_COMM_WORLD: every
// rank calls them in the same order, also one that wrote nothing.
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
    MPI_Abort(MPI_COMM_WORLD, 1);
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

// Ends the job unless `contiguous`: whether a region whose layout is only known
// at run time is contiguous. The functions above would send other elements than
// the region's.
extern "C" void dhir_comm_check_contiguous(int32_t contiguous) {
  if (contiguous)
    return;
  fprintf(stderr, "error: a task output's region is not contiguous in memory, "
                  "as MPI needs\n");
  MPI_Abort(MPI_COMM_WORLD, 1);
}
