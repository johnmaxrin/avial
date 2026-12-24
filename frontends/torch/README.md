# The torch frontend

`export.py --model NAME --out DIR` exports a model of `models.py` with torch-mlir's FX importer, directly to linalg on
tensors. `models.toml` lists the models and their tests. `frontends/README.md` has the contract, how to add a model, and the
status of the models of tiers 2 and 3; `tests/linalg/README.md` has the outcomes and timings of tiers 4 and 5.

## Unsupported

| Model | Stage | Op / pattern | Diagnostic |
|-------|-------|--------------|------------|
| `swin_t` | export | `aten.index.Tensor` by a module buffer (the table of relative positions) | `Heterogeneous lists are not supported` |
| `efficientnet_b0_b24` | lower-to-llvm | 611 linalg ops on 16 ranks | `LLVM ERROR: out of memory` |

Their hand-written tests check that they still fail that way ("Known limits" in `tests/linalg/README.md`).
