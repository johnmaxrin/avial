# Running DHIR's GPU checks on Colab

The kit in this directory runs DHIR programs on a Colab GPU (a Tesla T4) and writes a short report to paste back.
Colab gets everything from a bundle made here, so it needs neither access to this branch nor torch-mlir.

| File | Where it runs | What it does |
|---|---|---|
| `make_bundle.sh` | here | `build/colab/dhir-bundle-<sha>.tar.gz`: the source at HEAD plus the exported models (MLIR, inputs, PyTorch goldens); `--diff-since SHA` makes a small diff for a later round |
| `setup.sh` | Colab | installs LLVM/MLIR 23 (apt.llvm.org), Open MPI and hwloc, builds `libmlir_cuda_runtime` and DHIR; prints `SETUP OK` or `SETUP FAILED in step <name>` |
| `run_gpu_checks.sh` | Colab | runs checks (a) to (f) (see `gpu_checks.py`); writes `gpu_report.txt` and `gpu_logs.zip` |

## Here

```sh
tools/colab/make_bundle.sh          # prints the bundle's path, about 50 MB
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
   !tar -xzf /content/dhir-bundle-*.tar.gz -C /tmp avial/tools/colab/setup.sh && bash /tmp/avial/tools/colab/setup.sh
   ```

4. Run the checks (about 10 minutes):

   ```
   !bash /content/dhir/avial/tools/colab/run_gpu_checks.sh
   ```

   `--only REGEX` runs some of them, e.g. `--only '^a/'` for the small kernels or `--only mlp`.

5. Paste `/content/dhir/gpu_report.txt` back (the cell prints it too). If I ask for the logs, download
   `/content/dhir/gpu_logs.zip`:

   ```python
   from google.colab import files; files.download('/content/dhir/gpu_logs.zip')
   ```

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

Checks: (a) small kernels on one GPU node, plus `matmul_odd` with a fatbin; (b) the same on two GPU nodes, both
ranks sharing the T4; (c) one GPU rank and two CPU ranks in one MPMD launch (if mpirun cannot launch MPMD, as
Ubuntu 26.04's Open MPI cannot, these fail and say so); (d) mlp, resnet18 and transformer_block on those three
configs and on CPU-only configs of 1 and 3 ranks; (e) compute-sanitizer memcheck on `matmul_odd`;
(f) the profiler tables of the (d) runs, in the paper's column order.

The GPU configs in `tests/configs` are for the cluster's sm_61 GPUs. `setup.sh` reads the Colab GPU's compute
capability (7.5 on a T4) and sets `DHIR_GPU_ARCH=sm_75` in `colab_env.sh`, so the checks (and lit, run from there)
compile for the T4; the report header then says "GPU configs retargeted to sm_75". `run_gpu_checks.sh --gpu-arch
sm_NN` overrides it.

The weights are copied to the GPU on every call: device-resident weights are out of scope. The profiler's GPU
memcpy column measures what that costs.

`tests/linalg/GPU_PERFORMANCE.md` has the numbers of the runs of 2026-12-17.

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
