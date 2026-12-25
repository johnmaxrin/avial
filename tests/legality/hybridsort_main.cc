#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define MR1(p, n) (p), (p), int64_t(0), int64_t(n), int64_t(1)
extern "C" void hybridsort_bucket(float *, float *, int64_t, int64_t, int64_t,
                                  int32_t, float *, float *, int64_t, int64_t,
                                  int64_t, int32_t, int32_t *, int32_t *,
                                  int64_t, int64_t, int64_t, int32_t *,
                                  int32_t *, int64_t, int64_t, int64_t);
extern "C" int dhir_noop_mpi_init(void *, void *) { return 0; }
extern "C" int dhir_noop_mpi_finalize() { return 0; }

static int bucket(float x, const std::vector<float> &pivots) {
  int index = int(pivots.size()) / 2 - 1;
  for (int jump = int(pivots.size()) / 4; jump >= 1; jump /= 2)
    index += x < pivots[index] ? -jump : jump;
  return x < pivots[index] ? index : index + 1;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks, errors = 0, cases = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  for (int divisions : {8, 16}) {
    std::vector<float> pivots(divisions);
    for (int i = 0; i < divisions; ++i)
      pivots[i] = float(i) - divisions / 2;
    for (int size : {0, 1, 2, 7, 257, 1025, 4097}) {
      ++cases;
      std::vector<float> input(std::max(1, size));
      std::vector<int32_t> output(std::max(1, size), -1), expected(output);
      std::vector<int32_t> hist(divisions), expectedHist;
      for (int i = 0; i < size; ++i)
        input[i] = float((i * 17) % 101 - 50) / 5;
      for (int i = 0; i < divisions; ++i)
        hist[i] = 3 + i;
      expectedHist = hist;
      for (int i = 0; i < size; ++i)
        ++expectedHist[expected[i] = bucket(input[i], pivots)];
      hybridsort_bucket(MR1(input.data(), size), size,
                        MR1(pivots.data(), divisions), divisions,
                        MR1(output.data(), size), MR1(hist.data(), divisions));
      if (rank == 0 && (output != expected || hist != expectedHist)) {
        std::printf("FAIL size=%d bins=%d\n", size, divisions);
        ++errors;
      }
    }
    // A shifted overlap introduces a real cross-iteration dependence. At one
    // rank the local runtime guard must select the original serial schedule.
    // The existing MPI partitioner has no cross-rank alias versioning contract.
    if (ranks == 1) {
      ++cases;
      int size = 1025;
      std::vector<float> storage(size + 1), reference;
      for (int i = 0; i <= size; ++i)
        storage[i] = float((i * 13) % 61 - 30) / 3;
      reference = storage;
      std::vector<int32_t> hist(divisions, 7), expectedHist(hist);
      for (int i = 0; i < size; ++i) {
        int32_t bin = bucket(reference[i], pivots);
        std::memcpy(reference.data() + i + 1, &bin, sizeof(bin));
        ++expectedHist[bin];
      }
      auto *output = reinterpret_cast<int32_t *>(storage.data() + 1);
      hybridsort_bucket(MR1(storage.data(), size), size,
                        MR1(pivots.data(), divisions), divisions,
                        MR1(output, size), MR1(hist.data(), divisions));
      if (std::memcmp(storage.data(), reference.data(),
                      storage.size() * sizeof(float)) ||
          hist != expectedHist) {
        std::puts("FAIL overlapping arrays");
        ++errors;
      }
    }
  }
  MPI_Bcast(&errors, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank == 0)
    std::printf("%s: hybridsort %d cases\n", errors ? "FAIL" : "PASS", cases);
  MPI_Finalize();
  return errors ? 1 : 0;
}
