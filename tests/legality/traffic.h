#pragma once

#include <cmath>

#define MATRIX float *, float *, int64_t, int64_t, int64_t, int64_t, int64_t
extern "C" void kernel_2mm(int32_t, int32_t, int32_t, int32_t, float, float,
                           MATRIX, MATRIX, MATRIX, MATRIX, MATRIX);
extern "C" void kernel_jacobi(int32_t, int32_t, float *, float *, int64_t,
                              int64_t, int64_t, float *, float *, int64_t,
                              int64_t, int64_t);

extern "C" decltype(kernel_jacobi) observed_jacobi, hinted_jacobi;

static void report(const char *name, int steps, int rank) {
  unsigned long long local[] = {
      sent,    bcast,   gathered, allgathered,
      reduced, control, payload,  rank ? sent + gathered : 0};
  unsigned long long total[8];
  PMPI_Reduce(local, total, 8, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0,
              MPI_COMM_WORLD);
  if (!rank)
    std::printf("DELIVERY %s %d %llu %llu %llu %llu %llu %llu %llu %llu\n",
                name, steps, total[0], total[1], total[2], total[3], total[4],
                total[5], total[6], total[7]);
  sent = bcast = gathered = allgathered = reduced = control = 0;
  payload = sends = broadcasts = 0;
}

static int checkSingle(int rank, int steps, bool hinted = false) {
  std::vector<float> field(31), scratch(31, -1);
  for (int index = 0; index < 31; ++index)
    field[index] = float(index % 7) * 0.125f;
  auto expected = field, next = scratch;
  for (int step = 0; step < steps; ++step) {
    for (int index = 1; index < 30; ++index)
      next[index] = 0.33333 * (expected[index - 1] + expected[index] +
                               expected[index + 1]);
    for (int index = 1; index < 30; ++index)
      expected[index] = next[index];
  }
  tracking = true;
  auto kernel = hinted       ? hinted_jacobi
                : steps == 5 ? observed_jacobi
                             : kernel_jacobi;
  kernel(steps, 31, field.data(), field.data(), 0, 31, 1, scratch.data(),
         scratch.data(), 0, 31, 1);
  tracking = false;
  if (steps == 5) {
    report(hinted ? "hinted" : "observer", steps, rank);
    next[0] = next[1];
    return scratch != next || field != expected;
  }
  report("single", steps, rank);
  if (!rank || !steps)
    return field != expected || scratch != next;
  return scratch[1] != -1 || scratch[29] != next[29];
}

static int checkProducts(int rank) {
  std::vector<float> first(13 * 7, 2), second(7 * 9, 3), third(9 * 11, 4);
  std::vector<float> tmp(13 * 9, -1), result(13 * 11, 1);
  tracking = true;
  kernel_2mm(13, 9, 7, 11, 1, 2, MR2(tmp.data(), 13, 9),
             MR2(first.data(), 13, 7), MR2(second.data(), 7, 9),
             MR2(third.data(), 9, 11), MR2(result.data(), 13, 11));
  tracking = false;
  report("products", 1, rank);
  if (rank)
    return tmp.front() != -1 || result.front() != 1 || tmp.back() != 42 ||
           result.back() != 1514;
  return tmp != std::vector<float>(13 * 9, 42) ||
         result != std::vector<float>(13 * 11, 1514);
}
