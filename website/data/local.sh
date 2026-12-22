mpirun -np 3 bash -c '
  if (( OMPI_COMM_WORLD_RANK == 0 )); then
    export CUDA_VISIBLE_DEVICES=0
  else
    export CUDA_VISIBLE_DEVICES=
  fi
  exec "$@"
' bash ./matmul-demo
