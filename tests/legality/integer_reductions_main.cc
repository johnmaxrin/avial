#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define DECLARE(K)                                                             \
  extern "C" void reduce_##K(uint32_t *, uint32_t *, int64_t, int64_t,         \
                             int64_t, int64_t, int64_t)
DECLARE(addi);
DECLARE(muli);
DECLARE(minsi);
DECLARE(minui);
DECLARE(maxsi);
DECLARE(maxui);
DECLARE(andi);
DECLARE(ori);
DECLARE(xori);
DECLARE(multi);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }

static int32_t signedValue(uint32_t bits) {
  int32_t result;
  std::memcpy(&result, &bits, sizeof(bits));
  return result;
}
static uint32_t combine(unsigned kind, uint32_t a, uint32_t b) {
  switch (kind) {
  case 0:
    return a + b;
  case 1:
    return a * b;
  case 2:
    return signedValue(a) < signedValue(b) ? a : b;
  case 3:
    return std::min(a, b);
  case 4:
    return signedValue(a) > signedValue(b) ? a : b;
  case 5:
    return std::max(a, b);
  case 6:
    return a & b;
  case 7:
    return a | b;
  default:
    return a ^ b;
  }
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, errors = 0, cases = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  using Kernel = decltype(&reduce_addi);
  const Kernel kernels[] = {reduce_addi,  reduce_muli,  reduce_minsi,
                            reduce_minui, reduce_maxsi, reduce_maxui,
                            reduce_andi,  reduce_ori,   reduce_xori};
  for (unsigned kind = 0; kind < 10; ++kind)
    for (int64_t bins : {1, 4, 7})
      for (int64_t n : {0, 1, 2, 3, 7, 257, 1025, 4097}) {
        int64_t size = kind == 9 ? 2 * bins + n + 2 : bins + 2;
        std::vector<uint32_t> hist(size), expected(size);
        for (int64_t b = 0; b < size; ++b)
          hist[b] = expected[b] =
              UINT32_C(0x81234567) + uint32_t(b) * UINT32_C(0x456789ab);
        for (int64_t i = 0; i < n; ++i) {
          uint32_t weight = (uint32_t(i) * 1664525u + 1013904223u) | 1u;
          if (kind == 9) {
            expected[i % bins] = combine(2, expected[i % bins], weight);
            expected[bins + i % bins] ^= weight;
            expected[2 * bins + i] = weight;
          } else
            expected[i % bins] = combine(kind, expected[i % bins], weight);
        }
        auto kernel = kind == 9 ? reduce_multi : kernels[kind];
        kernel(hist.data(), hist.data(), 0, size, 1, n, bins);
        ++cases;
        if (rank == 0 && hist != expected) {
          ++errors;
          std::printf("FAIL kind=%u n=%lld bins=%lld\n", kind, (long long)n,
                      (long long)bins);
        }
      }
  MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (!rank)
    std::printf("%s: %d integer reduction cases\n", errors ? "FAIL" : "PASS",
                cases);
  MPI_Finalize();
  return errors ? 1 : 0;
}
