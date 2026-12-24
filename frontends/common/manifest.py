#!/usr/bin/env python3
"""The models each frontend is tested on: frontends/<frontend>/models.toml, one [[model]] table for each model, or for
each set of rank counts it is tested on, also for those with a hand-written test.

  manifest.py list [--frontend FE] [--tier N] [--local] [--bench]   the entries, as a table
  manifest.py ci-matrix --event EVENT [...]                         the CI jobs that run the generated tests, as JSON
  manifest.py bench-matrix [--frontends FE,...]                     the CI jobs that time the models, as JSON
  manifest.py unsupported-matrix [--frontends FE,...]               the CI jobs that check the unsupported ones, as JSON
  manifest.py check                                                 validates every manifest

Every entry has
  name         unique in its frontend; names the test
  source       the upstream class, constructor or file, in words
  upstream     URL of the project or file
  tier         0 to 5, as in tests/linalg/README.md; 2 to 5 for one with a generated test, which exports a model
  np           list of rank counts, each with a tests/configs/system_config_<N>_cpu.json
and may have
  model        what the exporter's --model takes (default: name): a key of MODELS in the models.py of the frontend, or
               of the one its frontend.toml names in models_from
  local        false for a model too big for a small machine (2 cores, 8 GB): conformance.py --local-only leaves it out.
               Must be false for tier 5, for more than 4 ranks and for a peak_rss_gb over 3 (default true)
  bench        true: bench.py --from-manifest --bench-only times it (default false)
  hetero       true: also a test on a cluster of a GPU node and two CPU nodes, under the mock GPU runtime (default
               false)
  peak_rss_gb  the largest process of export, compile and run, over all of np, on a machine with 2 cores
  seconds      export, compile and run on that machine; the CI jobs are packed by it
  test         a hand-written test, from the root of the repository: none is generated then
  status       "pass" (default) or "unsupported": the model does not work yet, and no test is generated. Then also
  stage          the step that fails, one of STAGES
  diagnostic     the first line of its error
  checks       table {rtol, atol, reason}: other tolerances than the exported ones, the same in every entry of a model.
               Looser ones (at most 1e-3) need the measurement that shows that the reference itself is off by that much;
               tighter ones are for outputs whose values are small. A hand-written test does not read it: it passes its
               own to conformance.py. A builder in models.py declares its own with the decorator `checks` instead
A model that is a file rather than a builder (ONNX) has, instead of being in MODELS,
  url          where to fetch it, with
  revision     the commit or tag of the repository it is in, and
  sha256       its checksum; and may have
  size_mb, opset   the file's, for the reader: no tool uses them
  inputs       list of tables {name, shape, dtype, low, high}: the static shape of an input whose dimensions are
               symbolic in the file, its type, and the range its random values are drawn from. Only name is required
Such a model must not have the name of a builder in MODELS.

gen_tests.py writes the tests. Standard library only.
"""
import argparse
import ast
import dataclasses
import hashlib
import json
import math
import pathlib
import re
import sys
import tomllib
import typing

import frontends

REPO = frontends.FRONTENDS.parent
STAGES = ("export", "dhir-bufferize", "linalg-to-dhir", "std-to-dhir", "dhir-to-mpi", "lower-to-llvm", "clang", "run",
          "compare", "mock GPU")
MAX_TOLERANCE = 1e-3
# The largest peak_rss_gb of a model that runs on a small machine: 4 ranks take several times the memory of one.
LOCAL_MAX_RSS_GB = 3
# What an entry without `seconds` counts for when tests are packed into CI jobs.
UNMEASURED_SECONDS = 600
# A change of these can change the outcome of any frontend's tests.
SHARED_PATHS = ("frontends/common/", "tests/lit.cfg.py", "tests/configs/", "tests/tools/", ".github/actions/",
                ".github/workflows/frontend-tests.yml")


class ManifestError(ValueError):
    """What is wrong with the manifests, one line per problem."""


def tolerance_options(rtol=None, atol=None):
    """The arguments with which emit_driver.py and conformance.py take these tolerances."""
    return [a for option, value in (("--rtol", rtol), ("--atol", atol)) if value is not None
            for a in (option, repr(value))]


@dataclasses.dataclass(frozen=True)
class Model:
    frontend: str
    name: str
    source: str
    upstream: str
    tier: int
    np: list
    model: str = ""
    local: bool = True
    bench: bool = False
    hetero: bool = False
    peak_rss_gb: float | None = None
    seconds: float | None = None
    test: str = ""
    status: str = "pass"
    stage: str = ""
    diagnostic: str = ""
    checks: dict | None = None
    url: str = ""
    revision: str = ""
    sha256: str = ""
    size_mb: float | None = None
    opset: int | None = None
    inputs: list | None = None

    @property
    def generated(self):
        """Whether gen_tests.py writes a test for it."""
        return self.status == "pass" and not self.test

    @property
    def test_stem(self):
        """Name of the generated test, without .test. lit needs file names that are unique in the whole suite, and the
        same model often runs through several frontends: all but the torch frontend's tests end in the frontend."""
        return self.name if self.frontend == "torch" else f"{self.name}_{self.frontend}"

    @property
    def tolerances(self):
        """The arguments of emit_driver.py for `checks`."""
        checks = self.checks or {}
        return tolerance_options(checks.get("rtol"), checks.get("atol"))


FIELDS = {f.name: f for f in dataclasses.fields(Model) if f.name != "frontend"}
REQUIRED = [n for n, f in FIELDS.items() if f.default is dataclasses.MISSING]


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


# How a field's value must look, by the type its dataclass field is declared with.
TYPES = {
    str: ("a non-empty line of text", lambda v: isinstance(v, str) and v.strip() == v != "" and v.isprintable()),
    bool: ("true or false", lambda v: isinstance(v, bool)),
    int: ("an integer", is_int),
    list: ("a non-empty list", lambda v: isinstance(v, list) and v),
    float | None: ("a positive number", lambda v: is_number(v) and v > 0),
    int | None: ("a positive integer", lambda v: is_int(v) and v > 0),
    dict | None: ("a table", lambda v: isinstance(v, dict)),
    list | None: ("a non-empty list", lambda v: isinstance(v, list) and v),
}


def builders(models_py):
    """The keys of the dict literal MODELS in a models.py, which is parsed, not imported: that would need the
    framework. None if there is no such file."""
    if not models_py.is_file():
        return None
    for node in ast.parse(models_py.read_text(), str(models_py)).body:
        targets = node.targets if isinstance(node, ast.Assign) else \
            [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == "MODELS" for t in targets):
            if not isinstance(node.value, ast.Dict) or not all(
                    isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.value.keys):
                raise ManifestError(f"{models_py}: MODELS must be a dict literal whose keys are strings")
            return {k.value for k in node.value.keys}
    raise ManifestError(f"{models_py}: no dict MODELS")


def input_problems(inputs):
    seen = set()
    for x in inputs:
        if not isinstance(x, dict) or not isinstance(x.get("name"), str) or \
                not x.keys() <= {"name", "shape", "dtype", "low", "high"}:
            yield f"inputs must be tables of name, shape, dtype, low and high, not {x!r}"
            continue
        if x["name"] in seen:
            yield f"input {x['name']} is there twice"
        seen.add(x["name"])
        shape = x.get("shape", [])
        if not isinstance(shape, list) or not all(is_int(d) and d > 0 for d in shape):
            yield f"input {x['name']}: shape must be a list of positive integers"
        if not isinstance(x.get("dtype", ""), str):
            yield f"input {x['name']}: dtype must be a string"
        if not all(is_number(x[k]) for k in ("low", "high") if k in x):
            yield f"input {x['name']}: low and high must be finite numbers"
        elif "low" in x and "high" in x and x["low"] > x["high"]:
            yield f"input {x['name']}: low is more than high"


def checks_problems(checks):
    tolerances = {k: v for k, v in checks.items() if k in ("rtol", "atol")}
    reason, valid = TYPES[str]
    if not tolerances or not checks.keys() <= {"rtol", "atol", "reason"} or "reason" not in checks:
        yield "checks must have rtol, atol or both, and the reason"
    elif not all(is_number(v) and 0 <= v <= MAX_TOLERANCE for v in tolerances.values()):
        yield f"checks: rtol and atol must be between 0 and {MAX_TOLERANCE:g}"
    elif not valid(checks["reason"]):
        yield f"checks: reason must be {reason}, not {checks['reason']!r}"


def file_problems(m, known_builders):
    """What is wrong with the fields of a model that is a file."""
    if not (m.url and m.revision and m.sha256):
        yield "a model file needs url, revision and sha256"
    if m.url and not m.url.startswith("https://"):
        yield "url must start with https://"
    if m.sha256 and not re.fullmatch(r"[0-9a-f]{64}", m.sha256):
        yield "sha256 must be 64 hexadecimal digits, in lower case"
    yield from input_problems(m.inputs or [])
    if m.model:
        yield "a model file is exported by the entry's name, so it has no model"
    if m.name in (known_builders or ()):
        yield f"a model file cannot have the name of a builder, and {m.name} is in MODELS"


def entry_problems(entry, known_builders, repo):
    """What is wrong with one [[model]] table."""
    if unknown := sorted(entry.keys() - FIELDS.keys()):
        yield f"unknown field(s) {', '.join(unknown)}"
    if missing := [n for n in REQUIRED if n not in entry]:
        yield f"missing field(s) {', '.join(missing)}"
    wrong = False
    for n in sorted(entry.keys() & FIELDS.keys()):
        expected, valid = TYPES[FIELDS[n].type]
        if not valid(entry[n]):
            wrong = True
            yield f"{n} must be {expected}, not {entry[n]!r}"
    if unknown or missing or wrong:
        return
    m = Model(frontend="", **entry)
    if not frontends.NAME.fullmatch(m.name) or m.name.endswith("_hetero"):
        yield "name must be lower-case letters, digits and _, and not end in _hetero"
    if not 0 <= m.tier <= 5:
        yield f"tier is {m.tier}; expected 0 to 5"
    elif m.generated and m.tier < 2:  # lit looks for the frontends' modules only when tiers 2 to 5 run
        yield f"tier is {m.tier}, but a generated test exports a model, so its tier is 2 to 5"
    if not all(is_int(n) and (repo / "tests" / "configs" / f"system_config_{n}_cpu.json").is_file() for n in m.np):
        yield f"np is {m.np}: each must have a tests/configs/system_config_<N>_cpu.json"
    elif len(set(m.np)) != len(m.np):
        yield f"np is {m.np}: a rank count is there twice"
    elif m.local and (m.tier == 5 or max(m.np) > 4):
        yield "local must be false for tier 5 and for more than 4 ranks"
    elif m.local and (m.peak_rss_gb or 0) > LOCAL_MAX_RSS_GB:
        yield f"local must be false for a peak_rss_gb over {LOCAL_MAX_RSS_GB}"
    if m.status not in ("pass", "unsupported"):
        yield f"status is {m.status!r}; expected pass or unsupported"
    elif m.status == "unsupported" and not (m.stage and m.diagnostic):
        yield "an unsupported model needs a stage and a diagnostic"
    elif m.status == "pass" and (m.stage or m.diagnostic):
        yield "only an unsupported model has a stage and a diagnostic"
    if m.stage and m.stage not in STAGES:
        yield f"stage is {m.stage!r}; expected one of {', '.join(STAGES)}"
    if m.test and not (repo / m.test).is_file():
        yield f"there is no test {m.test}"
    if m.hetero and not m.generated:
        yield "hetero adds to a generated test, and this entry has none"
    if m.checks is not None:
        yield from checks_problems(m.checks)
    if any(getattr(m, n) for n in ("url", "revision", "sha256", "size_mb", "opset", "inputs")):
        yield from file_problems(m, known_builders)
    elif known_builders is None:
        yield "its frontend has no models.py, so it needs the url, revision and sha256 of a file"
    elif (m.model or m.name) not in known_builders:
        yield f"no builder {m.model or m.name} in MODELS"


def load(root=frontends.FRONTENDS):
    """{frontend: [Model]} of every manifest under root, in the files' order; ManifestError if any is wrong."""
    root = pathlib.Path(root)
    registry = frontends.discover(root)
    models, problems = {}, []
    for fe in registry.values():
        models[fe.name] = []
        path = fe.dir / "models.toml"
        where = path.relative_to(root.parent)
        try:
            data = tomllib.loads(path.read_text())
            known = builders(root / (fe.models_from or fe.name) / "models.py")
        except FileNotFoundError:  # an empty one says that there are no models yet
            problems.append(f"{where}: no such file; every frontend has one")
            continue
        except (UnicodeDecodeError, tomllib.TOMLDecodeError, SyntaxError, ManifestError) as e:
            problems.append(f"{where}: {e}")
            continue
        entries = data.get("model", [])
        if data.keys() - {"model"} or not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
            problems.append(f"{where}: expected only [[model]] tables")
            continue
        seen, tolerances = set(), {}
        for i, entry in enumerate(entries, 1):
            found = list(entry_problems(entry, known, root.parent))
            name = entry.get("name")
            if not isinstance(name, str):
                name = f"number {i}"
            elif name in seen:
                found.append("the name is there twice")
            seen.add(name)
            if not found:
                m = Model(frontend=fe.name, **{"model": name, **entry})
                if m.status == "pass" and tolerances.setdefault(m.model, m.tolerances) != m.tolerances:
                    found.append(f"its checks differ from those of another entry of {m.model}; a model has one tolerance")
                models[fe.name].append(m)
            problems += [f"{where}: model {name}: {p}" for p in found]
    if problems:
        raise ManifestError("\n".join(problems))
    return models


def select(models, only=None, tiers=None, local=False, bench=False, pattern=None):
    """The entries of load() that match, whatever their status. only and tiers are collections, None for all; pattern is
    a regular expression searched in the name."""
    return [m for entries in models.values() for m in entries
            if (only is None or m.frontend in only) and (tiers is None or m.tier in tiers) and
            (m.local or not local) and (m.bench or not bench) and (not pattern or re.search(pattern, m.name))]


def tier_list(text):
    """The argparse type of a --tier option: {2, 3} for "2,3"."""
    tiers = {t.strip() for t in text.split(",")}
    if not tiers <= set("012345"):
        raise argparse.ArgumentTypeError(f"{text!r} is not a comma-separated list of tiers 0 to 5")
    return {int(t) for t in tiers}


def regex(text):
    """The argparse type of a --filter option."""
    try:
        re.compile(text)
    except re.error as e:
        raise argparse.ArgumentTypeError(f"{text!r} is not a regular expression: {e}")
    return text


def add_selection(ap):
    """Adds the options with which conformance.py and bench.py take their models from the manifests to a parser that has
    --models, --frontend and --np."""
    g = ap.add_argument_group("models from the manifests (frontends/<frontend>/models.toml)")
    g.add_argument("--from-manifest", action="store_true",
                   help="run the models the manifests list as passing, instead of --models: those of every frontend, "
                   "or of --frontend, each on the rank counts of its entry unless --np is given")
    g.add_argument("--tier", type=tier_list, metavar="N", help="only those of these tiers (comma-separated)")
    g.add_argument("--local-only", action="store_true", help="only those that fit a small machine (local = true)")
    g.add_argument("--filter", type=regex, metavar="REGEX", help="only those whose name matches this")


class Run(typing.NamedTuple):
    """One model that conformance.py or bench.py runs."""
    frontend: frontends.Frontend
    python: str       # the interpreter of its exporter
    model: str
    np: list          # its rank counts
    tolerances: list  # arguments of emit_driver.py
    unsupported: Model | None = None  # the entry of a model that is expected to fail as it says


def rank_counts(ap, text):
    """The value of --np as numbers; exits through ap.error if it is not a list of them."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts or not all(p.isdecimal() and int(p) > 0 for p in parts):
        ap.error(f"--np {text!r} is not a list of positive integers")
    return [int(p) for p in parts]


def runs(ap, args, default_np, bench=False, unsupported=False, root=frontends.FRONTENDS):
    """What conformance.py and bench.py run: a list of Run, from the options in args. A model with several entries is
    there once, with the rank counts of all. With unsupported, the unsupported entries instead, each for itself. Exits
    through ap.error if the options, or the manifests, are wrong."""
    if not args.from_manifest:
        if args.tier or args.local_only or args.filter or bench or unsupported:
            ap.error("the options that select from the manifests need --from-manifest")
        if args.models is None:
            ap.error("the following arguments are required: --models")
    elif args.models is not None:
        ap.error("--models and --from-manifest exclude each other")
    np = None if args.np is None else rank_counts(ap, args.np)
    try:
        if not args.from_manifest:
            fe = frontends.get(args.frontend or "torch", root)
            python = frontends.python_for(fe)
            return [Run(fe, python, m, np or default_np, []) for m in args.models.split(",")]
        only = {frontends.get(args.frontend, root).name} if args.frontend else None
        selected = select(load(root), only, args.tier, args.local_only, bench, args.filter)
        registry = frontends.discover(root)
        broken = [m for m in selected if m.status == "unsupported"]
        if unsupported:
            if not broken:
                ap.error("no unsupported model of the manifests matches")
            return [Run(registry[m.frontend], frontends.python_for(registry[m.frontend]), m.model, np or m.np,
                        m.tolerances, m) for m in broken]
        left_out = ", ".join(f"{m.frontend} {m.name} ({m.stage})" for m in broken)
        merged = {}
        for m in selected:
            if m.status == "pass":
                ranks, _ = merged.setdefault((m.frontend, m.model), (set(), m.tolerances))
                ranks.update(m.np)
        if not merged:
            ap.error("no model of the manifests matches" if not left_out else
                     f"only unsupported models of the manifests match: {left_out}")
        if left_out:
            print(f"{ap.prog}: leaving out unsupported models: {left_out}", file=sys.stderr)
        pythons = {fe: frontends.python_for(registry[fe]) for fe, _ in merged}
        return [Run(registry[fe], pythons[fe], model, np or sorted(ranks), tolerances)
                for (fe, model), (ranks, tolerances) in merged.items()]
    except (frontends.RegistryError, ManifestError) as e:
        ap.error(e)


def worst_diff(diffs):
    """The largest of the "max abs diff" values a driver printed, one per output, as JSON can hold it: a number, "nan" (if
    any is) or "inf"; None if there are none."""
    values = [float(d) for d in diffs]
    if any(math.isnan(v) for v in values):
        return "nan"
    worst = max(values, default=None)
    return worst if worst is None or math.isfinite(worst) else str(worst)


def write_json(path, rows):
    """Writes a tool's rows to a file, as a list of tables."""
    path.write_text(json.dumps(rows, indent=1) + "\n")


def changed_frontends(registry, changed):
    """The frontends whose tier-4 tests a pull request that changes these files must run: those with a change in their
    directory, their generated tests, their requirements or the files their frontend.toml lists in uses, or in the
    Python files of the frontend whose models they export; all of them for a change of SHARED_PATHS."""
    changed = [f for f in changed if not f.endswith(".md")]
    if any(f.startswith(SHARED_PATHS) for f in changed):
        return set(registry)

    def affects(file, fe):
        return file.startswith((f"frontends/{fe.name}/", f"tests/linalg/zoo/{fe.name}/")) or \
            fe.models_from and file.startswith(f"frontends/{fe.models_from}/") and file.endswith(".py")

    heavy = set()
    for name, fe in registry.items():
        files = frontends.requirements_files(fe) | set(fe.uses)
        if any(f in files or affects(f, fe) for f in changed):
            heavy.add(name)
    return heavy


def pack(models, limit):
    """Splits models into groups of at most limit seconds each (one that takes longer has a group of its own): the
    longest first, each into the first group with room for it."""
    def seconds(m):
        return m.seconds or UNMEASURED_SECONDS

    groups = []
    for m in sorted(models, key=lambda m: (-seconds(m), m.name)):
        group = next((g for g in groups if g[0] + seconds(m) <= limit), None)
        if group is None:
            group = [0, []]
            groups.append(group)
        group[0] += seconds(m)
        group[1].append(m)
    return groups


def downloads_digest(models):
    """What names the cache of the model files that a CI job fetches: a digest of the checksums of the models' files, ""
    if they have none."""
    files = sorted({m.sha256 for m in models if m.sha256})
    return hashlib.sha256(" ".join(files).encode()).hexdigest()[:16] if files else ""


def ci_matrix(registry, models, event, changed=(), only=None, tiers=None, pattern=None, max_minutes=40,
              mpis=("openmpi", "mpich"), hetero=False):
    """The jobs that run the generated tests, a list of tables:
      id                the job's name, which can also be that of an artifact
      frontend, tiers   lit's -Dfrontends and -Dtiers
      shard             "1/3": the first of the three jobs of this frontend and these tiers
      filter            lit's --filter, which selects the job's tests
      tests, seconds    how many they are, and the sum of their `seconds`
      requirements, python   as in the frontend's frontend.toml
      mpi               openmpi or mpich: every shard is there once for each of mpis
      downloads         the downloads_digest of its models
    A pull request gets tiers 2 and 3 of every frontend and tier 4 of those it changes; the other events get tier 4, or
    the tiers asked for. Tier 5 only runs when asked for, each test in a job of its own.
    With hetero, the jobs run the tests on a cluster with a GPU node instead (_hetero.test), which the others leave
    out: those of tiers 2 to 4, or of the tiers asked for, and none for a pull request."""
    if event == "pull_request":
        if hetero:
            return []
        heavy = changed_frontends(registry, changed)

        def wanted(m):
            return m.tier in (2, 3) or m.tier == 4 and m.frontend in heavy
    else:
        tiers = tiers or ({2, 3, 4} if hetero else {4})

        def wanted(m):
            return m.tier in tiers and (m.hetero or not hetero)
    kind, suffix = ("_hetero", "-gpu-mock") if hetero else ("", "")
    selected = [m for m in select(models, only, pattern=pattern) if m.generated and wanted(m)]
    jobs = []
    for name, fe in registry.items():
        for group in ({2, 3}, {4}, {5}):
            tests = [m for m in selected if m.frontend == name and m.tier in group]
            packed = pack(tests, 0 if group == {5} else max_minutes * 60)  # 0: every test in a job of its own
            for i, (seconds, members) in enumerate(packed, 1):
                stems = "|".join(sorted(m.test_stem for m in members))
                job_tiers = [str(t) for t in sorted({m.tier for m in members})]
                for mpi in mpis:
                    jobs.append({
                        "id": f"{name}-tier{'-'.join(job_tiers)}-{i}of{len(packed)}-{mpi}{suffix}",
                        "frontend": name, "tiers": ",".join(job_tiers), "shard": f"{i}/{len(packed)}",
                        "filter": rf"zoo/{name}/({stems}){kind}\.test$", "tests": len(members),
                        "seconds": round(seconds), "requirements": fe.requirements, "python": fe.python, "mpi": mpi,
                        "downloads": downloads_digest(members)})
    return jobs


def bench_matrix(registry, models, only=None):
    """The jobs that time the models with `bench = true`, a list of tables:
      id             the frontend whose models they time
      frontends      that one and those that export its models in another way, separated by spaces, if they have any
      requirements, python   as in their frontend.toml
      downloads      the downloads_digest of the models they time
    Frontends of the same models that also have the same requirements and interpreter share a job, so that their timings
    come from one machine. One with other requirements or another interpreter has a job of its own, and its timings do
    not compare with those of the others."""
    groups = {}
    for m in select(models, only, bench=True):
        if m.status == "pass":
            fe = registry[m.frontend]
            groups.setdefault((fe.models_from or fe.name, fe.requirements, fe.python), []).append(m)
    families = [family for family, _, _ in groups]
    jobs = []
    for (family, requirements, python), members in groups.items():
        names = {m.frontend for m in members}
        jobs.append({"id": family if families.count(family) == 1 else f"{family}-{'-'.join(sorted(names))}",
                     "frontends": " ".join(sorted(names, key=lambda n: (n != family, n))),
                     "requirements": requirements, "python": python, "downloads": downloads_digest(members)})
    return jobs


def unsupported_matrix(registry, models, only=None):
    """The jobs that check that the unsupported models still fail as recorded, a list of tables:
      id             its frontends, joined by hyphens
      frontends      those with the same requirements and interpreter, separated by spaces
      requirements, python   as in their frontend.toml
    Models with local = false are left out: some are recorded because they take too much memory."""
    groups = {}
    for m in select(models, only, local=True):
        if m.status == "unsupported":
            fe = registry[m.frontend]
            groups.setdefault((fe.requirements, fe.python), set()).add(fe.name)
    return [{"id": "-".join(sorted(names)), "frontends": " ".join(sorted(names)), "requirements": requirements,
             "python": python} for (requirements, python), names in groups.items()]


def mpi_list(text):
    """The argparse type of --mpi: ["openmpi", "mpich"] for "openmpi,mpich"."""
    mpis = [m.strip() for m in text.split(",")]
    if not set(mpis) <= {"openmpi", "mpich"} or len(set(mpis)) != len(mpis):
        raise argparse.ArgumentTypeError(f"{text!r} is not openmpi, mpich or both, separated by a comma")
    return mpis


def print_list(models):
    print("| frontend | name | tier | np | local | bench | status | peak RSS (GB) | seconds | test |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        test = m.test or (f"tests/linalg/zoo/{m.frontend}/{m.test_stem}.test" if m.generated else "")
        status = f"unsupported ({m.stage})" if m.status == "unsupported" else m.status
        print(f"| {m.frontend} | {m.name} | {m.tier} | {','.join(map(str, m.np))} | {'yes' if m.local else 'no'} | "
              f"{'yes' if m.bench else 'no'} | {status} | {m.peak_rss_gb or '-'} | {m.seconds or '-'} | {test} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("list", help="print the entries")
    p.add_argument("--frontend")
    p.add_argument("--tier", type=tier_list, help="comma-separated tiers")
    p.add_argument("--local", action="store_true", help="only those that fit a small machine")
    p.add_argument("--bench", action="store_true", help="only those bench.py times")
    p = sub.add_parser("ci-matrix", help="print the CI jobs that run the generated tests, as JSON")
    p.add_argument("--event", choices=("pull_request", "schedule", "workflow_dispatch"), default="workflow_dispatch")
    p.add_argument("--changed-files", metavar="FILE",
                   help="required for pull_request: the files it changes, one per line (- for standard input)")
    p.add_argument("--frontends", default="", help="comma-separated frontends (default: all)")
    p.add_argument("--tiers", type=tier_list,
                   help="not for pull_request: comma-separated tiers (default 4; with --hetero 2,3,4)")
    p.add_argument("--filter", type=regex, help="only entries whose name matches this regular expression")
    p.add_argument("--max-minutes", type=float, default=40, help="the most a job may take (default 40)")
    p.add_argument("--mpi", type=mpi_list, default=["openmpi", "mpich"],
                   help="the MPIs to run each shard with (default openmpi,mpich)")
    p.add_argument("--hetero", action="store_true", help="the jobs of the tests on a cluster with a GPU node instead")
    p = sub.add_parser("bench-matrix", help="print the CI jobs that time the models, as JSON")
    p.add_argument("--frontends", default="", help="comma-separated frontends (default: all)")
    p = sub.add_parser("unsupported-matrix", help="print the CI jobs that check the unsupported models, as JSON")
    p.add_argument("--frontends", default="", help="comma-separated frontends (default: all)")
    sub.add_parser("check", help="validate every manifest")
    args = ap.parse_args()
    if args.command == "ci-matrix" and args.event == "pull_request":
        if args.changed_files is None:
            ap.error("a pull_request needs --changed-files, which decides on its tier-4 tests")
        if args.tiers:
            ap.error("--tiers is not for a pull_request, whose tiers follow from the files it changes")
    try:
        registry, models = frontends.discover(), load()
        if args.command == "check":
            print(f"{sum(map(len, models.values()))} models in {len(models)} frontends")
        elif args.command == "list":
            only = {frontends.get(args.frontend).name} if args.frontend else None
            print_list(select(models, only, args.tier, args.local, args.bench))
        else:
            only = {frontends.get(f.strip()).name for f in args.frontends.split(",") if f.strip()} or None
            if args.command in ("bench-matrix", "unsupported-matrix"):
                matrix = bench_matrix if args.command == "bench-matrix" else unsupported_matrix
                print(json.dumps(matrix(registry, models, only)))
                return
            changed = []
            if args.changed_files:
                changed = (sys.stdin.read() if args.changed_files == "-" else
                           pathlib.Path(args.changed_files).read_text()).splitlines()
            print(json.dumps(ci_matrix(registry, models, args.event, changed, only, args.tiers, args.filter,
                                       args.max_minutes, args.mpi, args.hetero)))
    except (frontends.RegistryError, ManifestError, OSError) as e:
        sys.exit("\n".join(f"manifest.py: error: {line}" for line in str(e).splitlines()))


if __name__ == "__main__":
    main()
