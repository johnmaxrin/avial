# lit config for the DHIR test suite.
#   lit -sv tests                    # tiers 0,1,2 (default)
#   lit -sv tests -Dtiers=0,1,2,3    # what CI runs per PR
# Tiers 2-3 export from PyTorch; pip deps are in tests/linalg/requirements.txt.
# Tests may carry a `DHIR-CATEGORY: <tag>` comment; it is informational only (nothing reads it).
import os, shutil, subprocess, sys
import lit.formats

config.name = "DHIR"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir", ".test"]
config.test_source_root = os.path.dirname(os.path.abspath(__file__))
repo = os.path.dirname(config.test_source_root)
config.test_exec_root = os.environ.get("DHIR_TEST_OUTPUT", os.path.join(repo, "build", "lit_output"))
config.environment["DHIR_TEST_OUTPUT"] = config.test_exec_root  # scripts put work dirs here

# Dirs without lit RUN lines (legacy suites and support files). Remove a legacy dir once its tests have RUN lines.
config.excludes = ["polybench", "dhir", "mixed", "manual", "configs", "tools", "__pycache__"]

# Tier selection -> features, used as "// REQUIRES: tier1" in test files.
# A bad value would mark every test UNSUPPORTED and still pass, so reject it.
tiers_param = lit_config.params.get("tiers", "0,1,2")
tiers = [t.strip() for t in tiers_param.split(",") if t.strip()]
if not tiers or any(t not in ("0", "1", "2", "3") for t in tiers):
    lit_config.fatal(f"bad tiers={tiers_param!r}: expected a comma-separated subset of 0,1,2,3")
for t in tiers:
    config.available_features.add("tier" + t)
tools = os.path.join(config.test_source_root, "tools")

# Runtime tests need mpirun and must lower for its ABI. DHIR_MPI_IMPL overrides the detection; tests get the
# result as feature `openmpi` or `mpich`, as %mpi_impl, and (through env.sh) in the default DHIR_PIPELINE.
mpirun = os.environ.get("MPIRUN", "mpirun")
mpi_impl = os.environ.get("DHIR_MPI_IMPL", "")
if not mpi_impl and shutil.which(mpirun):
    mpi_impl = subprocess.run(["bash", os.path.join(tools, "mpi_impl.sh")], capture_output=True, text=True,
                              env={**os.environ, "MPIRUN": mpirun}).stdout.strip()
    if not mpi_impl:
        lit_config.warning(f"cannot tell which MPI {mpirun} belongs to; set DHIR_MPI_IMPL=openmpi or mpich")
if mpi_impl and mpi_impl not in ("openmpi", "mpich"):
    lit_config.fatal(f"bad DHIR_MPI_IMPL={mpi_impl!r}: expected openmpi or mpich")
if mpi_impl and shutil.which(mpirun):
    config.available_features.update(["mpi", mpi_impl])
elif tiers != ["0"]:
    lit_config.warning("no usable mpirun: runtime tests (tiers 1-3) will be UNSUPPORTED")

if os.environ.get("CI"):
    if "mpi" not in config.available_features:
        lit_config.fatal("no usable mpirun in CI")
    expected = os.environ.get("DHIR_EXPECT_MPI_IMPL")
    if expected and expected != mpi_impl:
        lit_config.fatal(f"CI expects MPI {expected!r} but found {mpi_impl!r}")
    if not shutil.which("FileCheck"):
        lit_config.fatal("FileCheck not found in CI")

# lit wipes the environment; pass through what the scripts / MPI need.
for k, v in os.environ.items():
    if k in ("PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CC", "CXX",
             "MPIRUN", "MPICC", "MPICXX") or \
       k.startswith(("DHIR_", "MLIR_", "OMPI_", "OMP_", "PMIX_", "PRTE_", "MPICH_", "HYDRA_", "I_MPI_", "UCX_")):
        config.environment[k] = v
config.environment["DHIR_MPI_IMPL"] = mpi_impl or "openmpi"

# Optional CUDA toolkit: DHIR_CUDA_PATH (else the one ptxas on PATH belongs to). Feature `ptxas` if it has ptxas,
# `libdevice` if it has nvvm/libdevice/libdevice.10.bc. gpu-module-to-binary finds both through CUDA_HOME.
# Without a toolkit, GPU tests only compile to PTX (gpu-binary-format=isa).
cuda_path = os.environ.get("DHIR_CUDA_PATH", "")
if not cuda_path and shutil.which("ptxas"):
    cuda_path = os.path.dirname(os.path.dirname(os.path.realpath(shutil.which("ptxas"))))
if cuda_path:
    config.environment["CUDA_HOME"] = cuda_path
    if os.access(os.path.join(cuda_path, "bin", "ptxas"), os.X_OK):
        config.available_features.add("ptxas")
        config.substitutions.append(("%ptxas", os.path.join(cuda_path, "bin", "ptxas")))
    if os.path.isfile(os.path.join(cuda_path, "nvvm", "libdevice", "libdevice.10.bc")):
        config.available_features.add("libdevice")

cache = os.environ.get("DHIR_MODEL_CACHE", os.path.expanduser("~/.cache/dhir-models"))
build_dir = os.environ.get("DHIR_BUILD_DIR", os.path.join(repo, "build"))
dhir_opt = os.environ.get("DHIR_OPT", os.path.join(build_dir, "bin", "dhir-opt"))
config_4_cpu = os.path.join(config.test_source_root, "configs", "system_config_4_cpu.json")
config_4_costs = os.path.join(config.test_source_root, "configs", "system_config_4_cpu_with_costs.json")
config_2_gpu = os.path.join(config.test_source_root, "configs", "system_config_2_gpu.json")
config_2_mixed = os.path.join(config.test_source_root, "configs", "system_config_2_mixed.json")
config_1_gpu = os.path.join(config.test_source_root, "configs", "system_config_1_gpu.json")
config_3_hetero = os.path.join(config.test_source_root, "configs", "system_config_3_hetero.json")
venv_python = os.path.join(repo, ".venv-linalg-tests", "bin", "python3")
python_exe = os.environ.get("DHIR_PYTHON") or (
    venv_python if os.access(venv_python, os.X_OK) else sys.executable
)
# The ONNX frontend (tiers 2-3) needs onnx and onnxscript (tests/linalg/requirements.txt). Only probe
# when those tiers run: the import takes a while, and a bad DHIR_PYTHON must not stop tier 0.
if "2" in tiers or "3" in tiers:
    try:
        have_onnx = subprocess.run([python_exe, "-c", "import onnx, onnxscript"],
                                   capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        have_onnx = False
    if have_onnx:
        config.available_features.add("onnx")
    elif os.environ.get("CI"):
        lit_config.fatal(f"onnx/onnxscript not importable by {python_exe} in CI")

config.substitutions += [
    ("%lower_to_llvmir", "bash " + os.path.join(tools, "lower_linalg_to_llvmir.sh")),
    ("%run_mpi", "bash " + os.path.join(tools, "build_and_run_mpi.sh")),
    ("%model_cache", cache),
    ("%frontends", os.path.join(repo, "frontends")),
    ("%driver_utils_dir", tools),
    ("%mpicc", os.environ.get("MPICC", "mpicc")),
    ("%dhir_opt", dhir_opt),
    ("%dhir_build", build_dir),
    ("%config_4_cpu", config_4_cpu),
    ("%config_4_costs", config_4_costs),
    ("%config_2_gpu", config_2_gpu),
    ("%config_2_mixed", config_2_mixed),
    ("%config_1_gpu", config_1_gpu),
    ("%config_3_hetero", config_3_hetero),
    ("%python", python_exe),
    ("%mpi_impl", mpi_impl or "openmpi"),
]
