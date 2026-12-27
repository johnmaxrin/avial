# Checking a shared DHIR schedule

Start with a Release build of `dhir-opt`, the runtime libraries and the four CTest binaries. Set `DHIR_BUILD_DIR` if the build directory is outside the repository. The MPI implementation used to compile the runtime must match the launcher.

```sh
ctest --test-dir build --no-tests=error --output-on-failure
lit -sv tests -Dtiers=0,1
python3 tests/legality/run.py --stages 1-8 --small-mvt --corpus
python3 tests/legality/run.py --stages 5 --measure-only
```

The table gives a starting point for tracing a change from the former decision to the current proof. Paths in the checks column are relative to this directory unless qualified.

| Former decision | Where to check it now | Boundary and failure behavior | Checks |
|---|---|---|---|
| Per-frontend placement and inferred broadcast flags | `kernelDescription`, `kernelPlacement`, `placementDemand` | One set of mapped or loop access facts per source revision. A missing relation removes the corresponding split. Produced tasks still undergo schedule analysis. | `compile/joint_selection.mlir`, `runtime/joint_selection.test` |
| Raw task assembly and multiple range decoders | `taskBuilder`, `shardRegion`, `bodyWrites` | Check each slot against actual views and stores. A partial overwrite keeps the seed. Contradictory explicit intervals fail import. | `compile/direct_interval.mlir`, `compile/shard_regions.mlir`, `compile/gpu_overwrite.mlir` |
| Independent task and shard ordering | `depGraph` | Dependencies include aliasing, captured memory, serial effects and control. Unknown storage keeps possible conflicts. A label cannot establish independence. | `compile/dependency_scale.test`, `compile/shard_independence.mlir`, `compile/mixed_schedule.mlir` |
| Late broadcast upgrades, snapshot invalidation and loop exit choices | `scheduleObservations`, `loopResidency`, `ownership`, `regionTransfer` | Scope a delivery to its version, owner, path and deadline. A changed cut, extra reader or alias can require publication. An unresolved required transfer fails before emission. | `compile/moving_rows.mlir`, `compile/loop_visibility.mlir`, `compile/nested_publications.mlir`, `../linalg/compile/exchange_chain.mlir` |
| Separate level and shard visitors | `emitSchedule` | Follow the checked blocks and strict alternatives. The conversion operates on a scratch module and installs it only on success. | `compile/mixed_schedule.mlir`, `../linalg/compile/depgraph_task_loop_epilogue.mlir` |
| Local thresholds and scatter selection in builders | `localExecution`, `reductionCompletion` | Prove independence per band and the exact combiner for private updates. Preserve order when no concurrent recipe is legal. | `compile/local_execution.test`, `compile/reduction_completion.mlir` |
| Per-launch GPU staging | `devicePlan`, `gpuStaging` | Only compatible bindings in the same rank arm can share storage. A host observer, intervening communication or unproved lifetime ends reuse. | `compile/gpu_mixed_tiles.mlir`, `../linalg/compile/gpu_tile_lifetime.mlir`, `../linalg/handwritten/gpu_reuse.mlir` |
| Projection limited to a bare induction variable | `projectedLoop`, `window` | For a static CPU window, check the producer covers every cell and each missing interval lies within its neighbor's slab. A full reader or a narrow sender prevents face-only supply. | `compile/projected_loops.mlir`, `runtime/projected_loops.test` |

The `compile/entry_cost.mlir` cases compare entry costs and actual broadcasts under default and forced placements, including tiny and substantial groups, tied scores, shared readers, fixed loop owners, a clobber and equivalent mapped, affine and SCF updates. The `compile/private_host_copy.mlir` cases vary the consumer node and visibility of host storage. The `compile/gpu_inplace_reuse.mlir` cases check in-place writes before and after GPU mapping and with idle peers.

Check fallback and binding failures with `compile/projection_fallback.mlir` and `compile/gpu_overlapping_views.mlir`. If a projected loop loses its entry guard, consumers must be replanned against the ordered loop. A GPU task cannot stage overlapping views separately when a later load needs the earlier store. The latter check also runs after GPU mapping and a bytecode restart.

The stencil oracle checks the two mixed observation masks as well as the generated mask, the all-true mask and the legacy unit marker. It verifies the received field and the peer's last input halo. The argmax driver checks caller-visible results on root by default. Its forced split also checks both intermediate results on every rank with `--check-peers`.

## Inspecting a window

```sh
build/bin/dhir-opt tests/shared/compile/projected_loops.mlir \
  tests/configs/system_config_2_cpu.json \
  --affine-to-dhir --linalg-to-dhir --std-to-dhir --lower-replicate \
  --distribute-min-work=0 --dhir-to-mpi --print-distribution-decisions \
  --print-ownership --dhir-comm-report -o /tmp/projected.mlir
```

Remove `--distribute-min-work=0` to inspect the default winner. The forced split on two equal nodes has activation rows `[0,33)` and `[33,66)`. The output owners need `[0,34)` and `[32,66)`. Look for a right depth of one on node zero and a left depth of one on node one. Row 32 goes to node one and row 33 goes to node zero. Each row spans eight channels of 66 floats. These two sends account for 4,224 logical bytes. The separate final delivery of 32 rows of two channels of 64 floats adds 16,384 bytes. A send and its matching receive describe the same payload.

The controls check both source representations, text and bytecode checkpoints, an independent batch split, multi-hop fallback and intervening observations. The runtime compares changed inputs with a C computation and repeats the split with invalid peer inputs. `compile/schedule_oracle.py` independently interprets a bounded integer stencil and a device chain. It tests altered communication, address, version, lifetime and wait events offline. Deliberately mismatched MPI operations never reach a launcher.

For measurements, use a separate unprofiled executable and compare the slowest rank's mean across alternating launch pairs. A profiling build synchronizes GPU copies and can attribute kernel time to them. Mock GPU checks cover the call sequence, mapping and lifetimes. They do not measure numerical correctness or GPU performance.
