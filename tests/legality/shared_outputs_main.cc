#include <mpi.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" void shared_outputs(float *, float *, int64_t, int64_t, int64_t,
                               int64_t, int64_t, int64_t);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, errors = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  for (int64_t n : {0, 1, 2, 7, 13, 33, 65}) {
    std::vector<float> a(2 * n + 1), expected;
    for (int64_t i = 0; i < 2 * n; ++i)
      a[i] = i % 3 ? 0.5f : 1.0e8f;
    expected = a;
    for (int64_t i = 0; i < n; ++i)
      for (int64_t j = 0; j < n; ++j) {
        float weight = float(i + j);
        expected[2 * i] += weight;
        expected[2 * j + 1] += weight;
      }
    shared_outputs(a.data(), a.data(), 0, n, 2, 2, 1, n);
    if (rank == 0 &&
        std::memcmp(a.data(), expected.data(), 2 * n * sizeof(float))) {
      std::printf("FAIL n=%lld\n", (long long)n);
      ++errors;
    }
  }
  MPI_Bcast(&errors, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank == 0)
    std::printf("%s: shared outputs 7 cases\n", errors ? "FAIL" : "PASS");
  MPI_Finalize();
  return errors ? 1 : 0;
}
