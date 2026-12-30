#include <mpi.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" void ownership_chain(float *, float *, int64_t, int64_t, int64_t,
                                int64_t);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, errors = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const int64_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 11, 16, 31};
  for (int64_t n : sizes) {
    std::vector<float> a(n + 4), expected(n + 4);
    for (int64_t i = 0; i < n + 4; ++i)
      a[i] = expected[i] = i * 0.25f + 0.5f;
    // The captured bias belongs to logical node zero. Changing its peer
    // copies must not change any owner's result or require a field refresh.
    if (rank)
      a[0] += rank * 8.0f;
    for (int64_t i = 1; i < n; ++i)
      expected[i] += expected[0];
    float factor = 2.0f;
#if CASE_KIND == 2
    factor = expected[1];
#endif
    bool runTail = true;
#if CASE_KIND == 3
    runTail = n > 4;
#elif CASE_KIND == 4
    runTail = n % 2;
#endif
    if (runTail) {
      for (int64_t i = 1; i < n; ++i)
        expected[i] *= factor;
      for (int64_t i = 1; i < n; ++i)
        expected[i] += expected[0];
    }
#if CASE_KIND == 1
    if (n > 1)
      expected[0] = expected[n - 1];
#endif
    ownership_chain(a.data(), a.data(), 0, n + 4, 1, n);
    bool observe = rank == 0;
#if CASE_KIND == 1
    // Replicated post-stage readers require valid data on every rank.
    observe = true;
#endif
    if (observe &&
        std::memcmp(a.data(), expected.data(), a.size() * sizeof(float))) {
      ++errors;
      std::printf("FAIL n=%lld\n", (long long)n);
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (!rank)
    std::printf("%s: 10 cases, observable prefix/suffix preserved\n",
                errors ? "FAIL" : "PASS");
  MPI_Finalize();
  return errors ? 1 : 0;
}
