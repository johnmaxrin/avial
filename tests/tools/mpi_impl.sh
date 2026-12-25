#!/usr/bin/env bash
# Prints which MPI ABI $MPIRUN (default mpirun) belongs to, as a dhir-opt --mpi-impl value:
# openmpi, or mpich for MPICH and its ABI-compatible derivatives (Hydra launcher).
# Prints nothing and exits 1 if mpirun is missing or unrecognised.
mpirun=${MPIRUN:-mpirun}
command -v "$mpirun" > /dev/null || exit 1

# The version banner is the cheap answer, but not a dependable one: Debian and Ubuntu build Open MPI 5 against a
# separately packaged PRRTE and ship its help files where it does not look, so `mpirun --version` prints only a
# "Sorry! You were supposed to get help about: version" message.
out=$("$mpirun" --version 2>&1)
case $out in
  *"Open MPI"* | *OpenRTE*) echo openmpi; exit 0 ;;
  *HYDRA* | *MPICH* | *"Intel(R) MPI"*) echo mpich; exit 0 ;;
esac

# Otherwise launch one process and look at what the launcher put in its environment: Open MPI sets
# OMPI_COMM_WORLD_SIZE, Hydra (MPICH and derivatives) sets PMI_SIZE.
env_out=$(timeout 60 "$mpirun" -np 1 env 2>/dev/null) || exit 1
case $env_out in
  *OMPI_COMM_WORLD_SIZE=*) echo openmpi ;;
  *PMI_SIZE=*) echo mpich ;;
  *) exit 1 ;;
esac
