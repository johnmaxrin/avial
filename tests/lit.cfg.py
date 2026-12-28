# lit config for the DHIR test suite.
#   lit -sv tests                    # tiers 0,1,2 (default)
#   lit -sv tests -Dtiers=0,1,2,3    # what CI runs per PR, by directory (lit-suite.yml)
#   lit -sv tests -Dtiers=4          # many kinds of model at moderate size (linalg-heavy-tests.yml, also per PR
#                                    # when it changes the compiler, the frontends or the tests)
#   lit -sv tests -Dtiers=5          # real-size models and real-GPU runs, started by hand
#   lit -sv tests/python -Dtiers=0 -Dpython_tools=1
#                                    # the Python tools' tests alone, without the compiler's tools (python-tools.yml):
#                                    # in CI, a missing mpirun or FileCheck is then no error, and the tests that need
#                                    # them are UNSUPPORTED (features `mpi`, `filecheck`). Nothing else changes.
#   lit -sv tests/linalg/zoo -Dzoo=1 -Dtiers=2,3 -Dfrontends=torch,onnx
#                                    # the tests generated from the frontends' manifests (frontends/README.md), which
#                                    # other runs leave out: those of the frontends named (default: torch,onnx)
# Tiers 2-5 export from PyTorch; pip deps are in tests/linalg/requirements.txt (tiers 4-5: requirements-heavy.txt).
# Tests may carry a `DHIR-CATEGORY: <tag>` comment; it is informational only (nothing reads it).
import json, os, re, shutil, subprocess, sys
import lit.formats

config.name = "DHIR"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir", ".test"]
config.test_source_root = os.path.dirname(os.path.abspath(__file__))
repo = os.path.dirname(config.test_source_root)
config.test_exec_root = os.environ.get("DHIR_TEST_OUTPUT", os.path.join(repo, "build", "lit_output"))
config.environment["DHIR_TEST_OUTPUT"] = config.test_exec_root  # scripts put work dirs here

# Dirs without lit RUN lines (legacy suites and support files). Remove a legacy dir once its tests have RUN lines.
config.excludes = ["dhir", "manual", "configs", "tools", "__pycache__",
                   "bench", "legality", "parboil", "rodinia"]

# Tier selection -> features, used as "// REQUIRES: tier1" in test files.
# A bad value would mark every test UNSUPPORTED and still pass, so reject it.
tiers_param = lit_config.params.get("tiers", "0,1,2")
tiers = [t.strip() for t in tiers_param.split(",") if t.strip()]
if not tiers or any(t not in ("0", "1", "2", "3", "4", "5") for t in tiers):
    lit_config.fatal(f"bad tiers={tiers_param!r}: expected a comma-separated subset of 0,1,2,3,4,5")
for t in tiers:
    config.available_features.add("tier" + t)
python_tools = lit_config.params.get("python_tools", "0")
if python_tools not in ("0", "1"):
    lit_config.fatal(f"bad python_tools={python_tools!r}: expected 0 or 1")
python_tools = python_tools == "1"

# The generated tests, tests/linalg/zoo/<frontend>/: -Dzoo=1 adds those of the frontends in -Dfrontends. The registry
# (frontends/common/frontends.py) is only read when one of the two is given.
zoo = lit_config.params.get("zoo", "0")
if zoo not in ("0", "1"):
    lit_config.fatal(f"bad zoo={zoo!r}: expected 0 or 1")
zoo = zoo == "1"
zoo_dir = os.path.join(config.test_source_root, "linalg", "zoo")
frontends_param = lit_config.params.get("frontends", "torch,onnx")
selected_frontends = [f.strip() for f in frontends_param.split(",") if f.strip()]
registry = {}
if zoo or "frontends" in lit_config.params:
    sys.path.insert(0, os.path.join(repo, "frontends", "common"))
    from frontends import RegistryError, discover
    sys.path.pop(0)
    try:
        registry = discover(os.path.join(repo, "frontends"))
    except RegistryError as e:
        lit_config.fatal(str(e))
    unknown = [f for f in selected_frontends if f not in registry]
    if unknown or not selected_frontends:
        lit_config.fatal(f"bad frontends={frontends_param!r}: expected a comma-separated subset of "
                         f"{','.join(registry)}")
if zoo:
    config.available_features.add("zoo")
    others = [f for f in registry if f not in selected_frontends]
    lit_config.note(f"generated tests of: {', '.join(selected_frontends)}" +
                    (f"; not of: {', '.join(others)} (-Dfrontends)" if others else ""))


def tests_to_leave_out():
    """File names of the tests that belong only to tiers this run leaves out, rather than reports as UNSUPPORTED:
    tiers 4 and 5 unless selected, so that a run of tiers 0-3 finds the same tests as before they existed
    (gpu-mock-tests.yml accepts no unsupported test), and tiers 0-3 when only heavier ones are selected. In the same
    way, the generated tests of tests/linalg/zoo, unless -Dzoo=1 and -Dfrontends select them."""
    left_out = {"4", "5"} - set(tiers)
    if not set(tiers) & {"0", "1", "2", "3"}:
        left_out |= {"0", "1", "2", "3"}
    out, kept = set(), set()
    for root, dirs, files in os.walk(config.test_source_root):
        dirs[:] = [d for d in dirs if d not in config.excludes]
        zoo_frontend = os.path.relpath(root, zoo_dir).split(os.sep)[0]  # ".." outside the zoo
        unselected = zoo_frontend != ".." and not (zoo and zoo_frontend in selected_frontends)
        for name in files:
            if not name.endswith(tuple(config.suffixes)):
                continue
            with open(os.path.join(root, name), errors="replace") as f:
                test_tiers = set(re.findall(r"\btier(\d)\b", "".join(l for l in f if "REQUIRES:" in l)))
            (out if unselected or (test_tiers and test_tiers <= left_out) else kept).add(name)
    if out & kept:  # lit excludes by file name, whatever the directory
        lit_config.fatal(f"tests this run leaves out and tests it runs share a file name: {', '.join(sorted(out & kept))}")
    return sorted(out)


config.excludes += tests_to_leave_out()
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
    lit_config.warning("no usable mpirun: runtime tests (tiers 1-5) will be UNSUPPORTED")

if shutil.which("FileCheck"):
    config.available_features.add("filecheck")

if os.environ.get("CI"):
    if "mpi" not in config.available_features and not python_tools:
        lit_config.fatal("no usable mpirun in CI")
    expected = os.environ.get("DHIR_EXPECT_MPI_IMPL")
    if expected and expected != mpi_impl:
        lit_config.fatal(f"CI expects MPI {expected!r} but found {mpi_impl!r}")
    if "filecheck" not in config.available_features and not python_tools:
        lit_config.fatal("FileCheck not found in CI")

# lit wipes the environment; pass through what the scripts / MPI need.
for k, v in os.environ.items():
    if k in ("PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CC", "CXX",
             "MPIRUN", "MPICC", "MPICXX") or \
       k.startswith(("DHIR_", "MLIR_", "OMPI_", "OMP_", "PMIX_", "PRTE_", "MPICH_", "HYDRA_", "I_MPI_", "UCX_",
                    "ASAN_", "LSAN_", "UBSAN_")):
        config.environment[k] = v
config.environment["DHIR_MPI_IMPL"] = mpi_impl or "openmpi"
# An empty DHIR_KERNEL_OPT (a workflow input left blank) counts as unset, for every tier: env.sh's default then applies.
# To test unoptimized kernels, set -O0.
if not os.environ.get("DHIR_KERNEL_OPT", "").strip():
    config.environment.pop("DHIR_KERNEL_OPT", None)

# Programs keep nothing on the GPU between tasks by default. The tests of GPU clusters let them keep all they can, as this
# is where a forgotten copy shows: under the mock runtime, a task that reads old device memory stops the program.
if not os.environ.get("DHIR_GPU_RESIDENCY", "").strip():
    config.environment["DHIR_GPU_RESIDENCY"] = "all"

# Optional CUDA toolkit: DHIR_CUDA_PATH (else the one ptxas on PATH belongs to). gpu-module-to-binary finds its tools
# through CUDA_HOME. Features: `ptxas-sm_NN` for each architecture its ptxas assembles, `fatbinary` if it has
# fatbinary, `libdevice` if it has nvvm/libdevice/libdevice.10.bc; `ptxas` (below) if its ptxas assembles %gpu_arch.
# Without a toolkit, GPU tests only compile to PTX (gpu-binary-format=isa).
cuda_path = os.environ.get("DHIR_CUDA_PATH", "")
ptxas_archs = set()
if not cuda_path and shutil.which("ptxas"):
    cuda_path = os.path.dirname(os.path.dirname(os.path.realpath(shutil.which("ptxas"))))
if cuda_path:
    config.environment["CUDA_HOME"] = cuda_path
    ptxas = os.path.join(cuda_path, "bin", "ptxas")
    if os.access(ptxas, os.X_OK):
        config.substitutions.append(("%ptxas", ptxas))
        # `ptxas --help` lists them ("Allowed values for this option: ... 'sm_61', ..."). If it does not, go by the
        # release: CUDA 10 added sm_75 (Turing), CUDA 13 dropped sm_50 to sm_72 (Maxwell, Pascal, Volta).
        try:
            ptxas_archs = set(re.findall(r"'(sm_\d+)'", subprocess.run(
                [ptxas, "--help"], capture_output=True, text=True, timeout=60).stdout))
            if not ptxas_archs:
                release = re.search(r"release (\d+)\.", subprocess.run(
                    [ptxas, "--version"], capture_output=True, text=True, timeout=60).stdout)
                if release:
                    major = int(release.group(1))
                    ptxas_archs = ({"sm_61"} if major < 13 else set()) | ({"sm_75"} if major >= 10 else set())
        except (OSError, subprocess.TimeoutExpired):
            pass
        if not ptxas_archs:
            lit_config.warning(f"cannot tell which GPU architectures {ptxas} assembles")
        config.available_features.update(f"ptxas-{a}" for a in ptxas_archs)
    if os.access(os.path.join(cuda_path, "bin", "fatbinary"), os.X_OK):
        config.available_features.add("fatbinary")
    if os.path.isfile(os.path.join(cuda_path, "nvvm", "libdevice", "libdevice.10.bc")):
        config.available_features.add("libdevice")

cache = os.environ.get("DHIR_MODEL_CACHE", os.path.expanduser("~/.cache/dhir-models"))
build_dir = os.environ.get("DHIR_BUILD_DIR", os.path.join(repo, "build"))
# The sanitizers the build's libraries were compiled with (the CMake option DHIR_SANITIZERS): programs that link them
# need the flag too (%mpicc and %cc have it, and env.sh adds it).
sanitizer_flags = ""
if os.path.isfile(os.path.join(build_dir, "CMakeCache.txt")):
    with open(os.path.join(build_dir, "CMakeCache.txt")) as f:
        m = re.search(r"^DHIR_SANITIZERS:[A-Z]*=(.+)$", f.read(), re.MULTILINE)
    if m:
        sanitizer_flags = " -fsanitize=" + m.group(1).replace(";", ",")
dhir_opt = os.environ.get("DHIR_OPT", os.path.join(build_dir, "bin", "dhir-opt"))
config_4_cpu = os.path.join(config.test_source_root, "configs", "system_config_4_cpu.json")
config_4_costs = os.path.join(config.test_source_root, "configs", "system_config_4_cpu_with_costs.json")

# The GPU configs: 1, 2 and 2 mixed GPU nodes, and 1 GPU node + 2 CPU nodes. All have the architecture of the
# cluster's GPUs (sm_61, Pascal). DHIR_GPU_ARCH=sm_NN (e.g. sm_75 for Colab's Tesla T4) retargets them: they are copied
# into the output dir with every GPU's "arch" replaced, and the tests use the copies. %gpu_arch is the architecture
# the GPU tests then compile for. system_config_1_t4.json (%config_1_t4) is never retargeted.
configs_dir = os.path.join(config.test_source_root, "configs")
gpu_configs = {name: os.path.join(configs_dir, f"system_config_{name}.json")
               for name in ("1_gpu", "2_gpu", "2_mixed", "3_hetero")}
config_1_t4 = os.path.join(configs_dir, "system_config_1_t4.json")


def config_gpu_archs(cfg):
    return {gpu["arch"] for node in cfg["nodes"].values() for gpu in node.get("gpus", [])}


own_archs = set()
for path in gpu_configs.values():
    with open(path) as f:
        own_archs |= config_gpu_archs(json.load(f))
if len(own_archs) != 1:
    lit_config.fatal(f"the GPU configs ({', '.join(gpu_configs.values())}) must share one GPU architecture, "
                     f"not {sorted(own_archs)}")
gpu_arch = os.environ.get("DHIR_GPU_ARCH") or next(iter(own_archs))
if not re.fullmatch(r"sm_\d+", gpu_arch):
    lit_config.fatal(f"DHIR_GPU_ARCH must be an NVIDIA architecture such as sm_61 or sm_75, not {gpu_arch!r}")
retarget_dir = os.path.join(config.test_exec_root, f"gpu_configs_{gpu_arch}")
for name, path in gpu_configs.items():
    with open(path) as f:
        cfg = json.load(f)
    if config_gpu_archs(cfg) == {gpu_arch}:
        continue
    for node in cfg["nodes"].values():
        for gpu in node.get("gpus", []):
            gpu["arch"] = gpu_arch
    os.makedirs(retarget_dir, exist_ok=True)
    gpu_configs[name] = os.path.join(retarget_dir, os.path.basename(path))
    with open(gpu_configs[name], "w") as f:
        json.dump(cfg, f, indent=2)
if gpu_arch in ptxas_archs:
    config.available_features.add("ptxas")
elif ptxas_archs:
    lit_config.note(f"the CUDA toolkit's ptxas ({cuda_path}) cannot assemble {gpu_arch}: tests that need ptxas are "
                    f"UNSUPPORTED (CUDA 13 dropped sm_50 to sm_72; CUDA 10 added sm_75)")
# DHIR_CONFIG_KIND (cpu, hetero or gpu; default cpu): the cluster of a runtime test that names no config
# (build_and_run_mpi.sh). Feature config-kind-<kind>, e.g. for tests whose GPU kernels need libdevice.
config_kind = os.environ.get("DHIR_CONFIG_KIND", "cpu")
if config_kind not in ("cpu", "hetero", "gpu"):
    lit_config.fatal(f"bad DHIR_CONFIG_KIND={config_kind!r}: expected cpu, hetero or gpu")
config.available_features.add(f"config-kind-{config_kind}")
gpu_runtime = os.environ.get("DHIR_GPU_RUNTIME", "mock")
if gpu_runtime not in ("mock", "cuda"):
    lit_config.fatal(f"bad DHIR_GPU_RUNTIME={gpu_runtime!r}: expected mock or cuda")
if config_kind != "cpu":
    lit_config.note(f"runtime tests without a config of their own run on {config_kind} clusters "
                    f"(GPU runtime: {gpu_runtime})")
cuda_features = sorted(f for f in config.available_features if f.startswith(("ptxas", "fatbinary", "libdevice")))
lit_config.note(f"GPU tests target {gpu_arch}; CUDA toolkit features: {' '.join(cuda_features) or 'none'}")

# The Python of the tests: the one on PATH, which need not be the one lit itself runs on.
python_exe = os.environ.get("DHIR_PYTHON") or shutil.which("python3") or sys.executable
# The model exports (tiers 2-5) need torch and torch-mlir (feature `torch`), and the ONNX frontend also onnx and
# onnxscript (feature `onnx`); tests/linalg/requirements.txt has them. Without them those tests are UNSUPPORTED (in
# CI, an error). Only probe when those tiers run: the imports take a while, and a bad DHIR_PYTHON must not stop
# tier 0.
# With -Dzoo=1, the same goes for the frontends selected (feature `frontend-<name>`), each with its own interpreter and
# the modules its frontend.toml names; a run without the torch or onnx frontend's tests then needs no torch or onnx.
if set(tiers) & {"2", "3", "4", "5"}:
    probes = [(feature, python_exe, modules, not zoo or feature in selected_frontends)
              for feature, modules in (("torch", "torch, torch_mlir"), ("onnx", "onnx, onnxscript"))]
    for name in selected_frontends if zoo else ():
        variable = registry[name].python_variable
        interpreter = os.environ.get(variable, "").strip() if variable else python_exe
        # "$... (not set)" is no program: the probe fails, and the message names the variable.
        probes.append((f"frontend-{name}", interpreter or f"${variable} (not set)", ", ".join(registry[name].probe),
                       True))
    for feature, interpreter, modules, required in probes:
        try:
            probe = subprocess.run([interpreter, "-c", f"import {modules}"], capture_output=True, text=True,
                                   errors="replace", timeout=120)
            # The last line of a traceback has the error.
            why = "" if probe.returncode == 0 else \
                (probe.stderr.strip().splitlines() or [f"exit status {probe.returncode}"])[-1]
        except (OSError, subprocess.TimeoutExpired) as e:
            why = str(e)
        if not why:
            config.available_features.add(feature)
        elif os.environ.get("CI") and required:
            lit_config.fatal(f"{modules} not importable by {interpreter} in CI: {why}")
        else:
            lit_config.note(f"{modules} not importable by {interpreter} ({why}): tests that need them are UNSUPPORTED")

config.substitutions += [
    ("%lower_to_llvmir", "bash " + os.path.join(tools, "lower_linalg_to_llvmir.sh")),
    ("%run_mpi", "bash " + os.path.join(tools, "build_and_run_mpi.sh")),
    ("%model_cache", cache),
    ("%frontends", os.path.join(repo, "frontends")),
    ("%driver_utils_dir", tools),
    ("%test_tools", tools),
    ("%mpicc", os.environ.get("MPICC", "mpicc") + sanitizer_flags),
    ("%cc", os.environ.get("CC", "cc") + sanitizer_flags),
    # mpirun with the flags env.sh gives it (Open MPI: --oversubscribe), for tests that launch a program themselves.
    ("%mpirun", " ".join([mpirun, os.environ.get("DHIR_MPIRUN_FLAGS",
                                                 "--oversubscribe" if mpi_impl == "openmpi" else "")]).strip()),
    ("%dhir_opt", dhir_opt),
    ("%dhir_build", build_dir),
    ("%config_4_cpu", config_4_cpu),
    ("%config_4_costs", config_4_costs),
    ("%configs", configs_dir),
    ("%config_2_gpu", gpu_configs["2_gpu"]),
    ("%config_2_mixed", gpu_configs["2_mixed"]),
    ("%config_1_gpu", gpu_configs["1_gpu"]),
    ("%config_3_hetero", gpu_configs["3_hetero"]),
    ("%config_1_t4", config_1_t4),
    ("%gpu_arch", gpu_arch),
    # The interpreters of frontends that have one of their own: %python_<name>. lit replaces in this order, so they come
    # before %python, and a name before any that it starts with (%python_jax2 before %python_jax).
    *((f"%python_{name}", os.environ.get(variable, "").strip() or f"{variable}-is-not-set")
      for name, variable in sorted({(fe.python, fe.python_variable) for fe in registry.values() if fe.python_variable},
                                   reverse=True)),
    ("%python", python_exe),
    # lit itself, for tests of this file, which run it on a suite they set up.
    ("%lit", f"{sys.executable} -c 'from lit.main import main; main()'"),
    # Tier 5 compiles its kernels with -O2 unless DHIR_KERNEL_OPT says otherwise.
    ("%tier5_kernel_opt", config.environment.get("DHIR_KERNEL_OPT", "-O2")),
    ("%mpi_impl", mpi_impl or "openmpi"),
]
