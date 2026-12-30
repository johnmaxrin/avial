#include <mpi.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static std::atomic<unsigned> workers{0};
extern "C" void stage6_worker() { ++workers; }
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }
extern "C" void local_guards(float *, float *, int64_t, int64_t, int64_t,
                             int64_t, int64_t, float *, float *, int64_t,
                             int64_t, int64_t, int64_t, int64_t, int64_t,
                             int64_t);

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int errors = 0, cases = 0;
  // Only P=1: a rank-local alias fallback does not version MPI partitioning.
  for (int mode = 0; mode < 6; ++mode)
    for (int64_t m : {0, 1, 63, 65, 4099, 8192}) {
      int64_t n = mode == 5 ? 1 : 2;
      int64_t row = m + 16, col = 1, aOffset = 3, bOffset = mode == 2 ? 4 : 3;
      if (mode == 0)
        row = m;
      if (mode == 4) {
        row = 1;
        col = n + 1;
      }
      if (mode == 5)
        row = 0; // Singleton leading dimension is still injective.
      bool alias = mode == 2 || mode == 3;
      std::vector<float> a(4 * n * (m + 16) + 128), b(a.size());
      for (unsigned i = 0; i < a.size(); ++i) {
        a[i] = float(i % 31) * 0.0625f;
        b[i] = -2.0f;
      }
      auto expectedA = a, expectedB = b;
      auto &expectedOutput = alias ? expectedA : expectedB;
      for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < m; ++j)
          expectedOutput[bOffset + i * row + j * col] =
              expectedA[aOffset + i * row + j * col] + 0.125f;
      float *output = alias ? a.data() : b.data();
      workers = 0;
      local_guards(a.data(), a.data(), aOffset, n, m, row, col, output, output,
                   bOffset, n, m, row, col, n, m);
      bool expectedActive = mode < 2 && m >= 4099;
      bool correct =
          !std::memcmp(a.data(), expectedA.data(), a.size() * sizeof(float)) &&
          !std::memcmp(b.data(), expectedB.data(), b.size() * sizeof(float));
      if (!correct || bool(workers.load()) != expectedActive) {
        ++errors;
        std::printf("FAIL mode=%d m=%lld correct=%d workers=%u\n", mode,
                    (long long)m, correct, workers.load());
      }
      ++cases;
    }
  std::printf("%s: %d layout/alias cases\n", errors ? "FAIL" : "PASS", cases);
  MPI_Finalize();
  return errors ? 1 : 0;
}
