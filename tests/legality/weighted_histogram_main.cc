#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define MR1(p, n) (p), (p), int64_t(0), int64_t(n), int64_t(1)
extern "C" void weighted_histogram(int32_t *, int32_t *, int64_t, int64_t,
                                   int64_t, int32_t *, int32_t *, int64_t,
                                   int64_t, int64_t, int64_t);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, errors = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  for (int64_t n : {0, 1, 2, 7, 257, 1025, 4097}) {
    std::vector<int32_t> weights(std::max<int64_t>(1, n));
    std::vector<int32_t> hist{3, 5, 7, 9}, expected(hist);
    for (int64_t i = 0; i < n; ++i) {
      weights[i] = int32_t((i * 17) % 13) - 6;
      expected[i % 4] += weights[i];
    }
    weighted_histogram(MR1(weights.data(), n), MR1(hist.data(), 4), n);
    if (rank == 0 && hist != expected) {
      std::printf("FAIL n=%lld\n", (long long)n);
      ++errors;
    }
  }
  MPI_Bcast(&errors, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank == 0)
    std::printf("%s: weighted histogram 7 cases\n", errors ? "FAIL" : "PASS");
  MPI_Finalize();
  return errors ? 1 : 0;
}
