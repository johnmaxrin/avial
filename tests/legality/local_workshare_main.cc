#include <mpi.h>
#include <omp.h>
#include <atomic>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef DEPTH
#define DEPTH 2
#endif
#ifndef ENABLED
#define ENABLED 1
#endif
#ifndef PERMUTED
#define PERMUTED 0
#endif

static std::atomic<uint64_t> workers{0}, threadsSeen{0};
extern "C" void stage6_worker() {
  workers.fetch_add(1, std::memory_order_relaxed);
  threadsSeen.fetch_or(uint64_t(1) << (omp_get_thread_num() % 64),
                       std::memory_order_relaxed);
}
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }
#if DEPTH == 2
extern "C" void local_workshare(float *, float *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, int64_t, int64_t, int64_t);
#else
extern "C" void local_workshare(float *, float *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, int64_t, int64_t, int64_t,
                                int64_t, int64_t);
#endif

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, errors = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const std::array<int64_t, 3> shapes[] = {
      {0, 0, 0},    {0, 9, 3},    {1, 0, 1},    {1, 1, 2},   {2, 2, 0},
      {1, 3, 1},    {2, 7, 3},    {3, 67, 2},   {5, 130, 3}, {1, 8194, 4},
      {2, 4099, 5}, {5, 2051, 3}, {17, 513, 2}, {257, 7, 2}};
  uint64_t activeCases = 0, sawMultipleThreads = 0;
  for (auto shape : shapes) {
    auto [n, m, width] = shape;
    if (DEPTH == 2)
      width = 1;
    int64_t length = n * m * width;
    std::vector<float> actual(std::max<int64_t>(1, length));
    for (int64_t i = 0; i < length; ++i)
      actual[i] = float(i % 37 - 18) * 0.0625f;
    auto expected = actual;
    auto offset = [&](int64_t i, int64_t j, int64_t k) {
      return PERMUTED ? (i * width + k) * m + j : (i * m + j) * width + k;
    };
    for (int64_t i = 0; i < n; ++i)
      for (int64_t j = 1; j < m - 1; ++j)
        for (int64_t k = 0; k < width; ++k) {
          auto &value = expected[offset(i, j, k)];
          if (DEPTH == 4) {
            for (float contribution : {1.0e20f, -1.0e20f, 3.25f})
              value = value + contribution;
          } else
            value = value + 0.125f;
        }
    workers = 0;
    threadsSeen = 0;
#if DEPTH == 2
    local_workshare(actual.data(), actual.data(), 0, n, m, m, 1, n, m, width);
#else
    int64_t d1 = PERMUTED ? width : m, d2 = PERMUTED ? m : width;
    local_workshare(actual.data(), actual.data(), 0, n, d1, d2, d1 * d2, d2, 1,
                    n, m, width);
#endif
    if (rank == 0 &&
        std::memcmp(actual.data(), expected.data(), length * sizeof(float))) {
      ++errors;
      std::printf("FAIL shape=%lld,%lld,%lld\n", (long long)n, (long long)m,
                  (long long)width);
    }
    uint64_t localWorkers = workers.load(), totalWorkers = 0;
    uint64_t localThreads = threadsSeen.load(), allThreads = 0;
    MPI_Allreduce(&localWorkers, &totalWorkers, 1, MPI_UINT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(&localThreads, &allThreads, 1, MPI_UINT64_T, MPI_BOR,
                  MPI_COMM_WORLD);
    activeCases += totalWorkers != 0;
    sawMultipleThreads |= allThreads && (allThreads & (allThreads - 1));
    if (ENABLED && n == 1 && m == 8194 && !totalWorkers) {
      ++errors;
      std::printf("FAIL new schedule never executed\n");
    }
  }
  if (ENABLED && omp_get_max_threads() > 1 && !sawMultipleThreads)
    ++errors;
  int allErrors;
  MPI_Allreduce(&errors, &allErrors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0)
    std::printf("%s: 14 worksharing cases, active=%llu, multiworker=%d\n",
                allErrors ? "FAIL" : "PASS", (unsigned long long)activeCases,
                bool(sawMultipleThreads));
  MPI_Finalize();
  return allErrors ? 1 : 0;
}
