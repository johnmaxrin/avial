#!/usr/bin/env bash
# Prints which MPI ABI $MPIRUN (default mpirun) belongs to, as a dhir-opt --mpi-impl value:
# openmpi, or mpich for MPICH and its ABI-compatible derivatives (Hydra launcher).
# Prints nothing and exits 1 if mpirun is missing or unrecognised.
out=$("${MPIRUN:-mpirun}" --version 2>&1) || exit 1
case $out in
  *"Open MPI"*) echo openmpi ;;
  *HYDRA* | *MPICH*) echo mpich ;;
  *) exit 1 ;;
esac
