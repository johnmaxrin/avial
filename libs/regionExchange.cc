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
#include <cstring>
#include <cstdlib>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// `elements` as an MPI count or displacement, or the end of the job if it does
// not fit one.
int mpiCount(int64_t elements) {
  if (elements < 0 || elements > INT_MAX) {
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

extern "C" void dhir_comm_allgather_rows(void *data, int64_t bytes,
                                         const int64_t *bounds,
                                         const int32_t *map, int32_t nodes,
                                         int32_t dims) {
  const auto *shape = bounds + 2 * nodes;
  int64_t row = 1;
  for (int d = 1; d < dims; ++d) {
    if (shape[d] < 0 || (row && shape[d] > INT_MAX / row))
      MPI_Abort(MPI_COMM_WORLD, 1);
    row *= shape[d];
  }
  std::vector<int64_t> counts(nodes);
  int64_t end = 0;
  for (int n = 0; n < nodes; ++n) {
    auto start = bounds[2 * n], size = bounds[2 * n + 1];
    if (start != end || size < 0 || size > shape[0] - end ||
        (row && size > INT_MAX / row)) {
      fprintf(stderr, "error: invalid allgather row interval\n");
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
    counts[n] = size * row;
    end += size;
  }
  dhir_comm_allgather(data, bytes, counts.data(), map, nodes);
}

// The compiler passes a ranked, 64-bit-index host descriptor for a blocking
// transfer. Preserve the basic MPI datatype so a dense peer can receive it.
extern "C" int dhir_comm_strided(const void *descriptor, int rank,
                                 int64_t width, MPI_Datatype element, int peer,
                                 int tag, MPI_Comm comm, int receive) {
  auto invalid = [&] {
    fprintf(stderr, "error: invalid or overflowing strided MPI buffer\n");
    MPI_Abort(comm, 1);
    std::abort();
  };
  struct Header {
    void *allocated;
    void *aligned;
    int64_t offset;
  };
  Header header;
  std::memcpy(&header, descriptor, sizeof(header));
  auto sizes = reinterpret_cast<const int64_t *>(
      static_cast<const char *>(descriptor) + sizeof(header));
  auto strides = sizes + rank;
  const auto limit = std::numeric_limits<MPI_Aint>::max();
  bool empty = false;
  for (int d = 0; d < rank; ++d) {
    if (sizes[d] < 0 || sizes[d] > INT_MAX)
      invalid();
    empty |= sizes[d] == 0;
  }
  MPI_Datatype type = element;
  void *data = header.aligned;
  if (!empty) {
    if (!data || width <= 0 || header.offset < 0 ||
        header.offset > limit / width)
      invalid();
    int64_t span = width, total = 1;
    for (int d = rank - 1; d >= 0; --d) {
      if (sizes[d] == 1)
        continue;
      if (strides[d] <= 0 || strides[d] > limit / width ||
          total > INT_MAX / sizes[d])
        invalid();
      total *= sizes[d];
      int64_t stride = strides[d] * width;
      if (stride > (limit - span) / (sizes[d] - 1))
        invalid();
      span += stride * (sizes[d] - 1);
    }
    auto offset = header.offset * width;
    if (offset > limit - span ||
        reinterpret_cast<uintptr_t>(data) > UINTPTR_MAX - (offset + span))
      invalid();
    data = static_cast<char *>(data) + offset;
    for (int d = rank - 1; d >= 0; --d) {
      if (sizes[d] == 1)
        continue;
      MPI_Datatype next;
      if (MPI_Type_create_hvector(int(sizes[d]), 1, strides[d] * width, type,
                                  &next) != MPI_SUCCESS)
        invalid();
      if (type != element)
        MPI_Type_free(&type);
      type = next;
    }
    if (type != element && MPI_Type_commit(&type) != MPI_SUCCESS)
      invalid();
  }
  int result =
      receive ? MPI_Recv(data, !empty, type, peer, tag, comm, MPI_STATUS_IGNORE)
              : MPI_Send(data, !empty, type, peer, tag, comm);
  if (type != element)
    MPI_Type_free(&type);
  return result;
}
