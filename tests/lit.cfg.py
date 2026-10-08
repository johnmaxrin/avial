# lit config for the DHIR test suite.
#   lit -sv tests -Dtiers=0,1        # CI per-PR
#   lit -sv tests -Dtiers=0,1,2      # nightly (default)
#   lit -sv tests -Dtiers=0,1,2,3    # + whole models (needs torch/torchvision/torch-mlir)
import os, shutil
import lit.formats

config.name = "DHIR"
config.test_format = lit.formats.ShTest(execute_external=False)
config.suffixes = [".mlir", ".test"]
config.test_source_root = os.path.dirname(os.path.abspath(__file__))
repo = os.path.dirname(config.test_source_root)
config.test_exec_root = os.environ.get("DHIR_TEST_OUTPUT", os.path.join(repo, "build", "lit_output"))

# Old/unrelated material that has no RUN lines. Add dirs here as you migrate them.
config.excludes = ["polybench", "dhir", "mixed", "manual", "configs", "tools", "__pycache__"]

# Tier selection -> features, used as "// REQUIRES: tier1" in test files.
tiers = lit_config.params.get("tiers", "0,1,2")
for t in tiers.split(","):
    config.available_features.add("tier" + t.strip())
if shutil.which(os.environ.get("MPIRUN", "mpirun")):
    config.available_features.add("mpi")

# lit wipes the environment; pass through what the scripts / MPI need.
for k, v in os.environ.items():
    if k in ("PATH", "HOME", "TMPDIR", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CC", "CXX") or \
       k.startswith(("DHIR_", "MLIR_", "OMPI_", "PMIX_", "PRTE_", "MPICH_", "HYDRA_", "I_MPI_", "UCX_")):
        config.environment[k] = v

tools = os.path.join(config.test_source_root, "tools")
cache = os.environ.get("DHIR_MODEL_CACHE", os.path.expanduser("~/.cache/dhir-models"))
config.substitutions += [
    ("%lower_to_llvmir", "bash " + os.path.join(tools, "lower_linalg_to_llvmir.sh")),
    ("%run_mpi", "bash " + os.path.join(tools, "build_and_run_mpi.sh")),
    ("%model_cache", cache),
]
