// Driver for profile_recv_bytes.test, 2 ranks: rank 1 sends 10 doubles and
// then 5, and rank 0 receives each into a buffer of 1000, the first with
// MPI_STATUS_IGNORE (as the generated code does) and the second with a status,
// which must still hold the count received.
#include "driver_utils.h"

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  static double buf[1000];
  int bad = 0;
  if (rank == 1) {
    MPI_Send(buf, 10, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    MPI_Send(buf, 5, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
  } else if (rank == 0) {
    MPI_Status status;
    int received = -1;
    MPI_Recv(buf, 1000, MPI_DOUBLE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Recv(buf, 1000, MPI_DOUBLE, 1, 1, MPI_COMM_WORLD, &status);
    MPI_Get_count(&status, MPI_DOUBLE, &received);
    if (received != 5 || status.MPI_SOURCE != 1 || status.MPI_TAG != 1) {
      printf("status: count %d, source %d, tag %d (want 5, 1, 1)\n", received,
             status.MPI_SOURCE, status.MPI_TAG);
      bad = 1;
    }
  }
  if (dhir_prof_report)
    dhir_prof_report();
  return dh_finish(rank, bad);
}
