bash tests/tools/build_and_run_mpi.sh \
  tests/linalg/handwritten/matmul_odd.mlir \
  --driver tests/linalg/handwritten/matmul_odd_driver.c \
  --config tests/configs/system_config_3_hetero.json \
  --np 3 --gpu --build-only ./matmul-demo
