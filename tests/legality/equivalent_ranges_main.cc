#include <mpi.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" void range_chain(float *, float *, int64_t, int64_t, int64_t,
                            float *, float *, int64_t, int64_t, int64_t,
                            int64_t, int64_t);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int errors = 0;
  const int64_t cases[][2] = {{0, 0}, {0, 1}, {0, 3}, {1, 1}, {1, 3},
                              {3, 2}, {3, 5}, {9, 0}, {9, 1}, {9, 4}};
  for (const auto &shape : cases) {
    int64_t n = shape[0], t = shape[1], size = n + 4;
    std::vector<float> a(size), b(size, -7), expectedA(size),
        expectedB(size, -7);
    for (int64_t i = 0; i < size; ++i)
      a[i] = expectedA[i] = float(i) + 0.5f;
    for (int64_t r = 0; r < t; ++r) {
      for (int64_t i = 0; i < size; ++i)
        expectedB[i] = expectedA[i] + 1.0f;
      for (int64_t i = 0; i < size; ++i)
        expectedA[i] = expectedB[i] * 2.0f;
    }
    range_chain(a.data(), a.data(), 0, size, 1, b.data(), b.data(), 0, size, 1,
                n, t);
    if (rank == 0 &&
        (std::memcmp(a.data(), expectedA.data(), size * sizeof(float)) ||
         std::memcmp(b.data(), expectedB.data(), size * sizeof(float)))) {
      std::printf("FAIL n=%lld t=%lld\n", (long long)n, (long long)t);
      ++errors;
    }
  }
  MPI_Bcast(&errors, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank == 0)
    std::printf("%s: 10 dynamic shapes, both observable buffers preserved\n",
                errors ? "FAIL" : "PASS");
  MPI_Finalize();
  return errors ? 1 : 0;
}
