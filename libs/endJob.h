#ifndef ENDJOB_H
#define ENDJOB_H

#include <mpi.h>

#include <cstdlib>

// Ends all ranks after an error. MPICH's MPI_Abort may return while its
// launcher is still stopping them, and this one must not go on to run tasks.
[[noreturn]] inline void endJob() {
  MPI_Abort(MPI_COMM_WORLD, 1);
  _Exit(1);
}

#endif // ENDJOB_H
