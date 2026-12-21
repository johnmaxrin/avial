// dh_finish_host under the mock GPU runtime and without it. The argument names
// the check that fails: "result" (a kernel result), "host" (a check that does
// not depend on kernel results) or "none".
#include "driver_utils.h"

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  const char *which = argc > 1 ? argv[1] : "none";
  int bad = strcmp(which, "result") == 0;
  int host_bad = strcmp(which, "host") == 0;
  return dh_finish_host(rank, bad, host_bad);
}
