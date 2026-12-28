# Running DHIR's GPU checks on Colab

The kit in this directory runs DHIR programs on a Colab GPU (a Tesla T4) and writes a short report to paste back.
Colab gets everything from a bundle made here, so it needs neither access to this branch nor torch-mlir.

| File | Where it runs | What it does |
|---|---|---|
| `make_bundle.sh` | here | `build/colab/dhir-bundle-<sha>.tar.gz`: the source at HEAD plus the exported models (MLIR, inputs, PyTorch goldens); `--diff-since SHA` makes a small diff for a later round, and `--baseline SHA` adds an older commit to compare with |
| `setup.sh` | Colab | installs LLVM/MLIR 23 (apt.llvm.org), Open MPI and hwloc, builds `libmlir_cuda_runtime` and DHIR; prints `SETUP OK` or `SETUP FAILED in step <name>` |
| `run_gpu_checks.sh` | Colab | runs checks (a) to (h) (see `gpu_checks.py`); writes `gpu_report.txt` and `gpu_logs.zip` |

## Here

```sh
tools/colab/make_bundle.sh          # prints the bundle's path, about 150 MB
```

## On Colab

Open a new notebook, choose **Runtime > Change runtime type > T4 GPU**, then run these cells in order.

1. Upload the bundle: drag `dhir-bundle-<sha>.tar.gz` into the Files pane on the left (it lands in `/content`), or
   run this cell and pick the file:

   ```python
   from google.colab import files; files.upload()
   ```

   A runtime starts empty every time, so to avoid uploading it again, keep the bundle in Google Drive instead and
   copy it in:

   ```python
   from google.colab import drive; drive.mount('/content/drive')
   !cp /content/drive/MyDrive/dhir-bundle-*.tar.gz /content/
   ```

2. (Optional) Keep the build on Google Drive, so that a new runtime does not rebuild everything (the build takes
   a few minutes):

   ```python
   from google.colab import drive; drive.mount('/content/drive')
   %env DHIR_COLAB_CACHE=/content/drive/MyDrive/dhir-colab
   ```

3. Set up (about 5 minutes on a fresh runtime: apt, then the build). It must end with `SETUP OK`:

   ```
   !tar -xzf "$(ls -t /content/dhir-bundle-*.tar.gz | head -1)" -C /tmp avial/tools/colab/setup.sh && bash /tmp/avial/tools/colab/setup.sh
   ```

   Both take the newest bundle in `/content`, so an older one may stay there.

4. Run the checks (roughly 20 to 30 minutes):

   ```
   !bash /content/dhir/avial/tools/colab/run_gpu_checks.sh
   ```

   `--only REGEX` runs some of them, e.g. `--only '^a/'` for the small kernels or `--only mlp`.

5. Paste `/content/dhir/gpu_report.txt` back (the cell prints it too). If I ask for the logs, download
   `/content/dhir/gpu_logs.zip`:

   ```python
   from google.colab import files; files.download('/content/dhir/gpu_logs.zip')
   ```

## On Kaggle

The same kit runs on a Kaggle notebook with **GPU T4 x2**, where the two ranks of check (b) and of the `gpu2` model
runs each get a T4 of their own. Each of these ranks is launched with `CUDA_VISIBLE_DEVICES` set to one GPU, since the
GPU nodes of that config have one GPU and the runtime matches ranks to nodes by the number of GPUs they see. Check (h)
and the `node2` runs, which need two GPUs, use a config of one node with two: there both ranks see both, and the
runtime gives each its own. Setup was checked there on 2026-12-19 (Ubuntu 24.04, 4 CPUs, 31 GB, CUDA 13.0, Open MPI
4.1.6, libcuda in `/usr/local/nvidia/lib64`).

1. Upload `dhir-bundle-<sha>.tar.gz` as a Kaggle dataset (**Create > New Dataset**). Kaggle unpacks it: the dataset
   holds `avial/` and `models/`, not the archive. In a new notebook, under **Settings**, choose **Accelerator > GPU
   T4 x2** and turn **Internet** on (setup downloads from apt.llvm.org and GitHub), then add the dataset with **Add
   Input**. Add only one bundle: the next cell takes the first one it finds under `/kaggle/input`.
2. Set up into `/kaggle/working`, so that the report and logs show in the notebook's Output:

   ```
   %env DHIR_COLAB=/kaggle/working/dhir
   ```

   Then this cell, which must end with `SETUP OK`. `/kaggle/input` is read-only and the build goes in
   `avial/build`, so it copies the source and links the models; `--toolchain-only` installs LLVM, Open MPI and
   `libmlir_cuda_runtime` (it ends with "toolchain ready; run setup.sh again with the bundle", and the cell goes on),
   then `--rebuild` builds from the copy:

   ```
   %%bash
   A=$(find /kaggle/input -path '*/avial/BUNDLE_INFO' | head -1)
   [ -n "$A" ] || { echo "no avial/BUNDLE_INFO under /kaggle/input: add the bundle's dataset"; exit 1; }
   A=$(dirname "$(dirname "$A")")
   echo "unpacked bundle: $A"; grep '^commit=' "$A/avial/BUNDLE_INFO"
   mkdir -p "$DHIR_COLAB" && rm -rf "$DHIR_COLAB/avial" && cp -r "$A/avial" "$DHIR_COLAB/" && ln -sfn "$A/models" "$DHIR_COLAB/models"
   bash "$DHIR_COLAB/avial/tools/colab/setup.sh" --toolchain-only && bash "$DHIR_COLAB/avial/tools/colab/setup.sh" --rebuild
   ```

3. Run the checks:

   ```
   !bash /kaggle/working/dhir/avial/tools/colab/run_gpu_checks.sh
   ```

   The report's GPU line lists both T4s and ends with `gpu2 config: a GPU per rank`.
4. Paste `/kaggle/working/dhir/gpu_report.txt` back; `gpu_logs.zip` is in the same directory, under the notebook's
   Output.

There is no Google Drive, so leave `DHIR_COLAB_CACHE` unset. After a restart, run steps 2 and 3 again. For a later
round, upload a new version of the dataset and run step 2 again (it rebuilds). Or add a diff from `--diff-since` to a
dataset and apply it to the copy: `!bash /kaggle/working/dhir/avial/tools/colab/setup.sh --apply <the .diff under
/kaggle/input>`, then step 3.

## Later rounds

If I send a diff (`dhir-update-<old>-<new>.diff`) and not a new bundle: upload it to `/content`, then

```
!bash /content/dhir/avial/tools/colab/setup.sh --apply /content/dhir-update-*.diff
!bash /content/dhir/avial/tools/colab/run_gpu_checks.sh
```

If the runtime was reset, `/content` is empty: start again from step 1 with the bundle, then apply the diff.

## What the report holds

A header (bundle commit and branch, GPU, driver, CUDA, LLVM and MPI versions, CPU count), one line per check
(`PASS|FAIL|TIMEOUT|SKIP name max_abs_diff`), then for each failure its step (compile or run), the command, the end of
its output and, for a GPU run, compute-sanitizer's summary of the same run, then the profiler table of every model run.
`max_abs_diff` is the largest difference from PyTorch per output for the models; the small kernels' drivers check
against their C reference with a tolerance and print only PASS or FAIL.

Checks: (a) small kernels on one GPU node, plus `matmul_odd` with a fatbin (every op is split over the nodes in (a) to
(c) and (h), as in lit; by default, ops this small would all run on the first node); (b) the same on two GPU nodes, both
ranks sharing the T4 (on a host with two GPUs, such as Kaggle's, a GPU per rank: the header says which); (c) one
GPU rank and two CPU ranks in one MPMD launch (if mpirun cannot launch MPMD, as Ubuntu 26.04's Open MPI cannot,
these fail and say so); (h) the same on one node with two GPUs, skipped on a host with one; (d) mlp, resnet18 and
transformer_block on those four configs and on CPU-only configs of 1 and 3 ranks; (e) compute-sanitizer memcheck on
`matmul_odd`; (f) the profiler tables of the (d) runs, in the paper's column order; (g) the time per call of the
models on the GPU configs with more and less kept on the GPU, below.

The GPU configs in `tests/configs` are for the cluster's sm_61 GPUs. `setup.sh` reads the Colab GPU's compute
capability (7.5 on a T4) and sets `DHIR_GPU_ARCH=sm_75` in `colab_env.sh`, so the checks (and lit, run from there)
compile for the T4; the report header then says "GPU configs retargeted to sm_75". `run_gpu_checks.sh --gpu-arch
sm_NN` overrides it.

Adjacent kernels can share verified device tiles. Additional caching depends on `DHIR_GPU_RESIDENCY`. All checks but (g) set it to
`all`, which tests the most of `libdhir_gpu`; to run them with another setting, set the variable before
`run_gpu_checks.sh`. The report's header names it. Each rank gets its share of the host's cores as
`OMP_NUM_THREADS`, unless that is set.

Check (g) times the models without the profiler, which waits for every copy: with `DHIR_GPU_RESIDENCY` set to `none`,
`weights` and `all` in turns, 3 runs of 20 calls each (`--rounds`, and four times `--iters`), after which one more call
is checked. It also times a larger model, resnet18 on 32 images of 224x224, with `all` on `gpu1`, `gpu2` and `node2`:
the small ones have too little work for two GPUs. A `node2` run that takes long enough to tell fails if a GPU had no
memory in use. A bundle made with `tools/colab/make_bundle.sh --baseline SHA` also holds commit SHA; setup then builds its
compiler and runtimes too (which takes as long again), and check (g) runs its programs in the same turns. It stays that
commit when a diff is applied to the bundle.

In the profiler tables, the GPU memcpy column has the time of the copies and GPU sync that of the kernels the host
waited for.

`tests/linalg/GPU_PERFORMANCE.md` has the numbers of the latest runs on Colab and Kaggle.

Optionally, to keep a free runtime from disconnecting during a long run, run this cell first: a background thread
that queries the GPU every 30 seconds (run it again after the runtime restarts).

```python
import threading, subprocess, time
def _keepalive(stop):
    while not stop.wait(30):
        subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"], capture_output=True)
_ka_stop = threading.Event()
threading.Thread(target=_keepalive, args=(_ka_stop,), daemon=True).start()
```
