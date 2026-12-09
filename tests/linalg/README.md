# linalg → DHIR test suite

Runtime tests bufferize with `mlir-opt`, then run `dhir-opt $DHIR_PIPELINE` (default
`--mpi-impl=openmpi --linalg-to-dhir --std-to-dhir --dhir-to-mpi --skip-mpi-init --lower-to-llvm`), link the
result with a C driver that owns `MPI_Init`/`MPI_Finalize`, and run it under `mpirun -np 4`. Compile-only tests
run just the dhir-opt passes they check.

| Tier | Where | What it covers |
|------|-------|----------------|
| 0 | `compile/` | FileCheck on dhir-opt output: partitioning, broadcast flags, depgraph and MPI lowering, plus negative checks. No MPI run. |
| 1 | `handwritten/` | One lowering feature per kernel (odd sizes, idle ranks, cost weights, broadcast, views, padding, …), checked numerically against a C reference. |
| 2 | `generated/blocks/`, `handwritten/matmul_relu` | Small composed blocks. `mlp` is exported from PyTorch; its outputs are committed. |
| 3 | `models/` | Whole models: PyTorch → torch-mlir → DHIR → executable (ResNet-18, batch 5). |

Tiers are lit features (`// REQUIRES: tierN`), so a test's directory is about where it came from, not its tier.

## Running

```sh
cmake -G Ninja -B build -DMLIR_DIR=... -DLLVM_DIR=... && ninja -C build dhir-opt dhir_runtime
lit -sv tests -Dtiers=0,1,2        # what CI runs
lit -sv tests -Dtiers=3            # needs models/requirements.txt (torch, torchvision, torch-mlir)
```

The tests need `FileCheck`; the runtime tests also need `mpirun`, `mpicc`/`mpicxx` (OpenMPI, since the pipeline
passes `--mpi-impl=openmpi`), clang, hwloc, `mlir-opt`, `mlir-translate` and `libmlir_c_runner_utils`.

Useful environment variables (see `tests/lit.cfg.py` and `tests/tools/env.sh` for all of them):
- `DHIR_BUILD_DIR`: build tree holding `bin/dhir-opt` and `libdhir_runtime.a` (default `build/`).
- `DHIR_TEST_OUTPUT`: lit output dir (default `build/lit_output`). Each run's work dir goes under `work/`, and is kept on failure.
- `DHIR_KEEP_WORK=1`: keep every work dir (bufferized/lowered MLIR, `.ll`, binary).
- `DHIR_MODEL_CACHE`: tier-3 export cache (default `~/.cache/dhir-models`). It is regenerated when `resnet18.py` changes.
- `DHIR_PYTHON`: Python for tier 3 (default `.venv-linalg-tests` if present, else lit's Python).
- `DHIR_PIPELINE`: override the dhir-opt flags. Runtime tests pick their cluster config per test (`--config`,
  default `configs/system_config_<np>_cpu.json`); `DHIR_CONFIG` only applies to `tools/lower_linalg_to_llvmir.sh`.

## Regenerating

- Tier 2 `mlp`: `python3 tests/linalg/generated/blocks/gen_mlp.py`, then commit the `.mlir` and `.bin` files.
- Tier 3: automatic, done by the first RUN line of `models/resnet18.test`.
