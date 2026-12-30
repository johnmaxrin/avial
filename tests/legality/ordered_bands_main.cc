#include <mpi.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" void ordered_band(float *, float *, int64_t, int64_t, int64_t,
                             int64_t, int64_t, int64_t, int64_t, int64_t);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int errors = 0;
  // Dynamic sizes: include empty loops, fewer rows than ranks, uneven shards,
  // and different ordered-reduction lengths in the same compiled executable.
  const int64_t cases[][3] = {{0, 7, 5}, {1, 7, 5}, {3, 7, 5}, {6, 7, 5},
                              {7, 7, 5}, {3, 1, 5}, {3, 2, 5}, {3, 0, 5},
                              {3, 7, 0}, {9, 13, 9}};
  for (const auto &shape : cases) {
    int64_t k = shape[0], m = shape[1], n = shape[2];
    std::vector<float> data(m * n + 1, 0), reference(m * n + 1, 0);
    for (int64_t i = 0; i < m * n; ++i)
      data[i] = reference[i] = float(i % 7) + 0.5f;
    for (int64_t r = 0; r < k; ++r) {
      float delta = r % 3 == 0 ? 1.0e20f : r % 3 == 1 ? -1.0e20f : 3.25f;
      for (int64_t i = 0; i < m * n; ++i)
        reference[i] += delta;
    }
    ordered_band(data.data(), data.data(), 0, m, n, n, 1, k, m, n);
    if (rank == 0 && std::memcmp(data.data(), reference.data(),
                                 m * n * sizeof(float)) != 0) {
      std::printf("FAIL k=%lld m=%lld n=%lld\n", (long long)k, (long long)m,
                  (long long)n);
      ++errors;
    }
  }
  MPI_Bcast(&errors, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank == 0)
    std::printf("%s: 10 dynamic shapes, bitwise ordered results\n",
                errors ? "FAIL" : "PASS");
  MPI_Finalize();
  return errors ? 1 : 0;
}
