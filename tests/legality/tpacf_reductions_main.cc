#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define MR1(p, n) (p), (p), int64_t(0), int64_t(n), int64_t(1)
#define MR2(p, n, m)                                                           \
  (p), (p), int64_t(0), int64_t(n), int64_t(m), int64_t(m), int64_t(1)
#define MR3(p, n, m, k)                                                        \
  (p), (p), int64_t(0), int64_t(n), int64_t(m), int64_t(k), int64_t(m) * (k),  \
      int64_t(k), int64_t(1)
extern "C" {
void tpacf(int32_t, int32_t, int32_t, float *, float *, int64_t, int64_t,
           int64_t, int64_t, int64_t, float *, float *, int64_t, int64_t,
           int64_t, int64_t, int64_t, int64_t, int64_t, float *, float *,
           int64_t, int64_t, int64_t, long long *, long long *, int64_t,
           int64_t, int64_t, long long *, long long *, int64_t, int64_t,
           int64_t, long long *, long long *, int64_t, int64_t, int64_t);
void ref_tpacf(int, int, int, const float *, const float *, const float *,
               long long *, long long *, long long *);
int dhir_noop_mpi_init(void *, void *) { return 0; }
int dhir_noop_mpi_finalize() { return 0; }
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, errors = 0, cases = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  for (int n : {0, 1, 2, 7, 17})
    for (int randomCount : {0, 1, 2, 5})
      for (int bins : {4, 13}) {
        std::vector<float> data(std::max(1, n * 3)),
            random(std::max(1, randomCount * n * 3)), bounds(bins + 1);
        for (size_t i = 0; i < data.size(); ++i)
          data[i] = float(int(i * 7 % 17) - 8) / 8.0f;
        for (size_t i = 0; i < random.size(); ++i)
          random[i] = float(int(i * 11 % 23) - 11) / 8.0f;
        for (int b = 0; b <= bins; ++b)
          bounds[b] = 3.0f - 6.0f * float(b) / float(bins);
        std::vector<long long> dd(bins + 4, 7), rr(bins + 4, 11),
            dr(bins + 4, 13);
        auto expectedDD = dd, expectedRR = rr, expectedDR = dr;
        ref_tpacf(n, randomCount, bins, data.data(), random.data(),
                  bounds.data(), expectedDD.data(), expectedRR.data(),
                  expectedDR.data());
        tpacf(n, randomCount, bins, MR2(data.data(), n, 3),
              MR3(random.data(), randomCount, n, 3),
              MR1(bounds.data(), bins + 1), MR1(dd.data(), bins + 4),
              MR1(rr.data(), bins + 4), MR1(dr.data(), bins + 4));
        ++cases;
        if (!rank &&
            (dd != expectedDD || rr != expectedRR || dr != expectedDR)) {
          ++errors;
          std::printf("FAIL n=%d random=%d bins=%d\n", n, randomCount, bins);
        }
      }
  MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (!rank)
    std::printf("%s: %d tpacf cases\n", errors ? "FAIL" : "PASS", cases);
  MPI_Finalize();
  return errors ? 1 : 0;
}
