#include <mpi.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define MR2(p, n, m)                                                           \
  (p), (p), int64_t(0), int64_t(n), int64_t(m), int64_t(m), int64_t(1)
extern "C" void multifield_stencil(float *, float *, int64_t, int64_t, int64_t,
                                   int64_t, int64_t, float *, float *, int64_t,
                                   int64_t, int64_t, int64_t, int64_t, int64_t,
                                   int64_t);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }

#if MEASURE_HALO
static bool tracking = false;
static unsigned long long payload = 0, sends = 0, broadcasts = 0;
static unsigned long long sent, bcast, gathered, allgathered, reduced, control;
extern "C" int MPI_Send(const void *buffer, int count, MPI_Datatype type,
                        int dest, int tag, MPI_Comm comm) {
  if (tracking) {
    int bytes;
    PMPI_Type_size(type, &bytes);
    payload += uint64_t(count) * bytes;
    sent += uint64_t(count) * bytes;
    ++sends;
  }
  return PMPI_Send(buffer, count, type, dest, tag, comm);
}
extern "C" int MPI_Bcast(void *buffer, int count, MPI_Datatype type, int root,
                         MPI_Comm comm) {
  if (tracking) {
    int rank, size, bytes;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &size);
    PMPI_Type_size(type, &bytes);
    if (rank == root) {
      payload += uint64_t(count) * bytes * (size - 1);
      if (type == MPI_INT && count == size && broadcasts < 2)
        control += uint64_t(count) * bytes * (size - 1);
      else
        bcast += uint64_t(count) * bytes * (size - 1);
      ++broadcasts;
    }
  }
  return PMPI_Bcast(buffer, count, type, root, comm);
}
// Count logical delivery bytes. Exclude the local copy, count each
// allgather contribution once per remote reader, and model allreduce as
// one reduction to a root followed by fan-out.
extern "C" int MPI_Gatherv(const void *s, int n, MPI_Datatype t, void *r,
                           const int counts[], const int displs[],
                           MPI_Datatype rt, int root, MPI_Comm comm) {
  if (tracking) {
    int rank, bytes;
    PMPI_Comm_rank(comm, &rank);
    if (rank != root) {
      PMPI_Type_size(t, &bytes);
      payload += uint64_t(n) * bytes;
      gathered += uint64_t(n) * bytes;
    }
  }
  return PMPI_Gatherv(s, n, t, r, counts, displs, rt, root, comm);
}
extern "C" int MPI_Allgatherv(const void *s, int n, MPI_Datatype t, void *r,
                              const int counts[], const int displs[],
                              MPI_Datatype rt, MPI_Comm comm) {
  if (tracking) {
    int rank, size, bytes;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &size);
    PMPI_Type_size(rt, &bytes);
    payload += uint64_t(counts[rank]) * bytes * (size - 1);
    allgathered += uint64_t(counts[rank]) * bytes * (size - 1);
  }
  return PMPI_Allgatherv(s, n, t, r, counts, displs, rt, comm);
}
extern "C" int MPI_Allreduce(const void *s, void *r, int n, MPI_Datatype t,
                             MPI_Op op, MPI_Comm comm) {
  if (tracking) {
    int rank, size, bytes;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &size);
    PMPI_Type_size(t, &bytes);
    if (!rank) {
      payload += 2 * uint64_t(n) * bytes * (size - 1);
      reduced += 2 * uint64_t(n) * bytes * (size - 1);
    }
  }
  return PMPI_Allreduce(s, r, n, t, op, comm);
}
#endif

#if TRAFFIC_MATRIX
#include "traffic.h"
#endif

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, errors = 0, cases = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#if TRAFFIC_MATRIX
  errors += checkProducts(rank);
  for (int steps : {0, 1, 3, 9, 5})
    errors += checkSingle(rank, steps);
  errors += checkSingle(rank, 5, true);
#endif
  for (int64_t n :
#if TRAFFIC_MATRIX
       {3, 17})
    for (int64_t steps : {0, 1, 3, 9}) {
#elif MEASURE_HALO
       {17})
    for (int64_t steps : {5}) {
#else
       {2, 3, 4, 5, 6, 9, 17})
    for (int64_t steps : {0, 1, 2, 5}) {
#endif
      std::vector<float> a(n * 4), c(n * 4);
      for (int64_t i = 0; i < n * 4; ++i) {
        a[i] = float(i % 13) * 0.125f + 0.5f;
        c[i] = float(i % 7) * 0.25f - 1.0f;
      }
      auto expectedA = a, expectedC = c, b = a, d = c;
#if INITIAL_BRANCH
      if (n <= 4)
        expectedC = d = a;
#endif
      const int64_t radius =
#if WIDE_HALO
          2;
#else
          1;
#endif
      for (int64_t t = 0; t < steps; ++t) {
        for (int64_t i = radius; i < n - radius; ++i)
          for (int j = 0; j < 4; ++j) {
            auto k = i * 4 + j;
            float sum = (expectedA[k - 4] + expectedA[k]) + expectedA[k + 4];
            b[k] = sum * 0.125f + expectedC[k - 4 * radius] * 0.25f;
            d[k] = expectedC[k] * 0.5f + expectedA[k + 4] * 0.125f;
          }
#if CONDITIONAL_UPDATE
        if (n > 4)
#endif
          for (int64_t i = radius; i < n - radius; ++i)
            for (int j = 0; j < 4; ++j) {
              expectedA[i * 4 + j] = b[i * 4 + j];
              expectedC[i * 4 + j] = d[i * 4 + j];
            }
      }
#if !CONDITIONAL_UPDATE && (!MEASURE_HALO || TRAFFIC_MATRIX)
      // The reference comes from logical zero. Force stale initial versions
      // on peers, including the untouched borders of every resident field.
      if (rank && steps) {
        for (float &v : a)
          v += 32.0f;
        for (float &v : c)
          v -= 32.0f;
      }
#endif
#if MEASURE_HALO
      tracking = true;
#endif
      multifield_stencil(MR2(a.data(), n, 4), MR2(c.data(), n, 4), n, steps);
#if MEASURE_HALO
      tracking = false;
#if TRAFFIC_MATRIX
      report(n == 3 ? "narrow" : "multi", steps, rank);
#endif
#endif
      ++cases;
      // Post-loop memref.copy observes the state on every rank.
      if (std::memcmp(a.data(), expectedA.data(), a.size() * sizeof(float)) ||
          std::memcmp(c.data(), expectedC.data(), c.size() * sizeof(float))) {
        ++errors;
        std::printf("FAIL rank=%d n=%lld steps=%lld\n", rank, (long long)n,
                    (long long)steps);
      }
    }
  MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#if MEASURE_HALO && !TRAFFIC_MATRIX
  unsigned long long local[] = {payload, sends, broadcasts}, total[3];
  MPI_Reduce(local, total, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0,
             MPI_COMM_WORLD);
  if (!rank)
    std::printf("TRAFFIC payload=%llu sends=%llu broadcasts=%llu\n", total[0],
                total[1], total[2]);
#endif
  if (!rank)
    std::printf("%s: %d multi-field cases\n", errors ? "FAIL" : "PASS", cases);
  MPI_Finalize();
  return errors ? 1 : 0;
}
