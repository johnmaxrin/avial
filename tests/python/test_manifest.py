"""frontends/common/manifest.py: the manifests of the repository, what it rejects in one, the selections and the CI
jobs it plans. No framework is needed."""
import contextlib
import io
import json
import math
import pathlib
import re
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "frontends" / "common"))
import frontends  # noqa: E402
import gen_tests  # noqa: E402
import manifest  # noqa: E402

GOOD = {"name": "small", "source": "a class", "upstream": "https://example.org", "tier": 2, "np": [4]}
MODELS_PY = 'import torch\n\nMODELS = {"small": small, "big": lambda: small(3)}\n'


def toml(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(toml, value)) + "]"
    return json.dumps(value)


class TempRepo(unittest.TestCase):
    """A repository with a frontend `own` that has a models.py, a `twin` that exports the same builders, and a `files`
    frontend without a models.py."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = pathlib.Path(self.tmp.name)
        self.root = self.repo / "frontends"
        (self.repo / "requirements.txt").write_text("")
        (self.repo / "own.txt").write_text("")
        (self.repo / "tests").mkdir()
        (self.repo / "tests" / "configs").symlink_to(REPO / "tests" / "configs")
        for name, models_from in (("files", ""), ("own", ""), ("twin", "own")):
            d = self.root / name
            d.mkdir(parents=True)
            (d / "export.py").write_text("")
            requirements = "own.txt" if name == "own" else "requirements.txt"
            (d / "frontend.toml").write_text(
                f'name = "{name}"\ndescription = "x"\nrequirements = "{requirements}"\nprobe = ["json"]\n'
                f'golden = "torch"\nmodels_from = "{models_from}"\n')
            (d / "models.toml").write_text("")
        (self.root / "own" / "models.py").write_text(MODELS_PY)

    def write(self, frontend, *entries):
        (self.root / frontend / "models.toml").write_text("\n".join(
            "[[model]]\n" + "".join(f"{k} = {toml(v)}\n" for k, v in e.items()) for e in entries))

    def load(self):
        return manifest.load(self.root)

    def edit(self, frontend, old, new):
        """Replaces a text in the frontend.toml of a frontend, or appends new if old is ""."""
        file = self.root / frontend / "frontend.toml"
        text = file.read_text()
        file.write_text(text.replace(old, new) if old else text + new)

    def matrix(self, event, **kwargs):
        return manifest.ci_matrix(frontends.discover(self.root), self.load(), event, **{"mpis": ["mpich"], **kwargs})


class Repository(unittest.TestCase):
    """The manifests in this repository."""

    def test_valid(self):
        models = manifest.load()
        self.assertEqual(models.keys(), frontends.discover().keys())

    def test_every_model_test_is_in_a_manifest(self):
        """The tests that run a model through conformance.py or an exporter, except those of the tools themselves."""
        listed = {m.test for entries in manifest.load().values() for m in entries}
        linalg = REPO / "tests" / "linalg"
        tests = {str(p.relative_to(REPO)) for d in (linalg / "models", linalg / "generated") for p in d.rglob("*.test")
                 if re.search(r"^# RUN:.*%frontends/\w+/(export|conformance)\.py", p.read_text(), re.MULTILINE)}
        self.assertTrue(tests)
        self.assertEqual(sorted(tests - listed), [])

    def test_tiers_and_models_match_the_tests(self):
        for entries in manifest.load().values():
            for m in entries:
                if not m.test:
                    continue
                with self.subTest(frontend=m.frontend, model=m.name):
                    text = (REPO / m.test).read_text()
                    self.assertIn(f"tier{m.tier}", re.search(r"# REQUIRES: (.*)", text)[1])
                    self.assertRegex(text, rf"--models? {m.model}\b")
                    ranks = {int(n) for n in re.findall(r"RUN:.*--np (\d+)", text)}
                    if m.stage != "export":
                        self.assertEqual(ranks, set(m.np))

    def test_generated_tests_and_jobs(self):
        """Every generated test is in one job for each MPI: tiers 2 to 4 of a pull request that changes everything, tier
        5 when asked for, and the tests with a GPU node in jobs of their own."""
        registry, models = frontends.discover(), manifest.load()
        jobs = [j for event, options in (("pull_request", {"changed": ["tests/lit.cfg.py"]}),
                                         ("workflow_dispatch", {"tiers": {5}}),
                                         ("schedule", {"hetero": True}),
                                         ("workflow_dispatch", {"tiers": {5}, "hetero": True}))
                for j in manifest.ci_matrix(registry, models, event, mpis=["mpich"], **options)]
        tests = [f"DHIR :: {path.relative_to('tests')}" for path in gen_tests.generate(REPO)]
        for test in tests:
            self.assertEqual(sum(bool(re.search(j["filter"], test)) for j in jobs), 1, test)
        for j in jobs:
            self.assertEqual(sum(bool(re.search(j["filter"], test)) for test in tests), j["tests"], j["id"])

    def test_status_table(self):
        """The counts in frontends/README.md: models that pass, those of them with local = false apart, and unsupported
        ones."""
        text = (REPO / "frontends" / "README.md").read_text()
        table = {fe: tuple(map(int, counts)) for fe, *counts in
                 re.findall(r"^\| \[`(\w+)`\]\(\w+/README\.md\) \| (\d+) \| (\d+) \| (\d+) \|$", text, re.MULTILINE)}
        self.assertEqual(table, {fe: (sum(m.status == "pass" and m.local for m in entries),
                                      sum(m.status == "pass" and not m.local for m in entries),
                                      sum(m.status == "unsupported" for m in entries))
                                 for fe, entries in manifest.load().items()})


class Load(TempRepo):
    def test_defaults(self):
        self.write("own", GOOD, {**GOOD, "name": "large", "model": "big", "np": [3, 8], "local": False,
                                 "peak_rss_gb": 1.5, "seconds": 90})
        self.write("twin", GOOD)
        models = self.load()
        small, large = models["own"]
        self.assertEqual((small.model, small.local, small.bench, small.status, small.generated, small.test_stem),
                         ("small", True, False, "pass", True, "small_own"))
        self.assertEqual((large.name, large.model, large.np, large.seconds), ("large", "big", [3, 8], 90))
        self.assertEqual(models["twin"][0].model, "small")
        self.assertEqual(models["files"], [])

    def test_torch_tests_have_no_suffix(self):
        self.assertEqual(manifest.Model(frontend="torch", **GOOD).test_stem, "small")

    def test_model_files(self):
        self.write("files", {**GOOD, "url": "https://example.org/a.onnx", "revision": "abc", "sha256": "0" * 64,
                             "size_mb": 1.5, "opset": 12,
                             "inputs": [{"name": "x", "shape": [6, 3], "dtype": "float32", "low": 0, "high": 1.5}]})
        entry = self.load()["files"][0]
        self.assertEqual((entry.model, entry.opset, entry.inputs[0]["shape"]), ("small", 12, [6, 3]))

    def test_bad_entries(self):
        file = {"url": "https://example.org/a.onnx", "revision": "abc", "sha256": "0" * 64}
        for frontend, change, message in (
                ("own", {"tier": None}, "missing field.s. tier"),
                ("own", {"colour": "red"}, "unknown field.s. colour"),
                ("own", {"tier": 6}, "tier is 6"),
                ("own", {"tier": True}, "tier must be an integer"),
                ("own", {"tier": 1}, "a generated test exports a model, so its tier is 2 to 5"),
                ("own", {"np": []}, "np must be a non-empty list"),
                ("own", {"np": [5]}, "np is .5.: each must have a tests/configs/system_config_<N>_cpu.json"),
                ("own", {"np": [4, 4]}, "a rank count is there twice"),
                ("own", {"np": [8]}, "local must be false"),
                ("own", {"tier": 5}, "local must be false"),
                ("own", {"peak_rss_gb": 3.1}, "local must be false for a peak_rss_gb over 3"),
                ("own", {"local": "no"}, "local must be true or false"),
                ("own", {"name": "none"}, "no builder none in MODELS"),
                ("own", {"model": "none"}, "no builder none in MODELS"),
                ("twin", {"model": "none"}, "no builder none in MODELS"),
                ("own", {"name": "small_hetero", "model": "small"}, "not end in _hetero"),
                ("own", {"name": "../small", "model": "small"}, "name must be lower-case letters"),
                ("own", {"source": "two\nlines"}, "source must be a non-empty line"),
                ("own", {"status": "broken"}, "status is 'broken'"),
                ("own", {"status": "unsupported", "stage": "export"}, "needs a stage and a diagnostic"),
                ("own", {"status": "unsupported", "stage": "x", "diagnostic": "y"}, "stage is 'x'"),
                ("own", {"stage": "export", "diagnostic": "y"}, "only an unsupported model"),
                ("own", {"seconds": 0}, "seconds must be a positive number"),
                ("own", {"seconds": math.inf}, "seconds must be a positive number"),
                ("own", {"name": ["small"]}, "model number 1: name must be a non-empty line"),
                ("own", {"test": "tests/none.test"}, "there is no test tests/none.test"),
                ("own", {"test": "own.txt", "hetero": True}, "hetero adds to a generated test"),
                ("own", {"checks": {"rtol": 5e-4}}, "checks must have rtol, atol or both, and the reason"),
                ("own", {"checks": {"rtol": 0.01, "reason": "r"}}, "between 0 and 0.001"),
                ("own", {"checks": {"rtol": 5e-4, "reason": True}}, "checks: reason must be a non-empty line of text"),
                ("own", {"checks": {"rtol": 5e-4, "ptol": 1, "reason": "r"}}, "checks must have rtol, atol or both"),
                ("files", {}, "needs the url, revision and sha256"),
                ("files", {"url": file["url"]}, "a model file needs url, revision and sha256"),
                ("files", {**file, "url": "http://example.org"}, "url must start with https://"),
                ("files", {**file, "sha256": "ABC"}, "sha256 must be 64 hexadecimal digits"),
                ("files", {**file, "inputs": [{"shape": [1]}]}, "inputs must be tables of name"),
                ("files", {**file, "inputs": [{"name": "x", "shape": ["N"]}]}, "list of positive integers"),
                ("files", {**file, "inputs": [{"name": "x"}, {"name": "x"}]}, "input x is there twice"),
                ("files", {**file, "inputs": [{"name": "x", "low": "0"}]}, "low and high must be finite numbers"),
                ("files", {**file, "inputs": [{"name": "x", "high": math.nan}]}, "low and high must be finite numbers"),
                ("files", {**file, "inputs": [{"name": "x", "low": 5, "high": 1}]}, "low is more than high"),
                ("files", {**file, "model": "small"}, "so it has no model"),
                ("twin", file, "a model file cannot have the name of a builder")):
            with self.subTest(message=message, change=change):
                for fe in ("own", "twin", "files"):
                    self.write(fe)
                self.write(frontend, {k: v for k, v in {**GOOD, **change}.items() if v is not None})
                with self.assertRaisesRegex(manifest.ManifestError, f"frontends/{frontend}/models.toml: .*{message}"):
                    self.load()

    def test_every_problem_is_listed(self):
        self.write("own", {**GOOD, "tier": 7}, GOOD, GOOD)
        self.write("twin", {**GOOD, "np": [5]})
        with self.assertRaises(manifest.ManifestError) as e:
            self.load()
        self.assertEqual(len(str(e.exception).splitlines()), 4, e.exception)
        self.assertIn("frontends/own/models.toml: model small: the name is there twice", str(e.exception))

    def test_bad_files(self):
        file = self.root / "own" / "models.toml"
        for text, message in (('[[models]]\nname = "a"\n', "expected only ..model.. tables"),
                              ("model = [1]\n", "expected only ..model.. tables"),
                              ("[[model]\n", ".*line 1"), (None, "no such file")):
            with self.subTest(text=text):
                if text is None:
                    file.unlink()
                else:
                    file.write_text(text)
                with self.assertRaisesRegex(manifest.ManifestError, f"^frontends/own/models.toml: {message}"):
                    self.load()

    def test_a_model_has_one_tolerance(self):
        """conformance.py and bench.py run a model once for all its entries."""
        loose = {**GOOD, "name": "loose", "model": "small", "checks": {"rtol": 5e-4, "reason": "r"}}
        self.write("own", GOOD, loose)
        with self.assertRaisesRegex(manifest.ManifestError, "model loose: its checks differ from those of another"):
            self.load()
        self.write("own", loose, {**loose, "name": "again", "checks": {"rtol": 5e-4, "reason": "the same"}})
        self.assertEqual(len(self.load()["own"]), 2)
        self.write("own", loose, {**loose, "name": "hand", "test": "own.txt"})
        self.assertEqual(len(self.load()["own"]), 2, "--from-manifest runs the model of a hand-written test too")
        self.write("own", loose, {**GOOD, "status": "unsupported", "stage": "run", "diagnostic": "d"})
        self.assertEqual(len(self.load()["own"]), 2, "an unsupported entry does not run")

    def test_models_py_is_parsed_not_imported(self):
        path = self.root / "own" / "models.py"
        self.assertEqual(manifest.builders(path), {"small", "big"})
        path.write_text("MODELS = dict(small=1)\n")
        with self.assertRaisesRegex(manifest.ManifestError, "MODELS must be a dict literal"):
            manifest.builders(path)
        path.write_text("OTHER = {}\n")
        with self.assertRaisesRegex(manifest.ManifestError, "no dict MODELS"):
            manifest.builders(path)
        self.assertIsNone(manifest.builders(self.root / "files" / "models.py"))


class Select(TempRepo):
    def test_filters(self):
        self.write("own", GOOD, {**GOOD, "name": "big", "tier": 4, "np": [8], "local": False, "bench": True})
        self.write("twin", {**GOOD, "tier": 3})
        models = self.load()

        def names(*args, **kwargs):
            return [f"{m.frontend}:{m.name}" for m in manifest.select(models, *args, **kwargs)]

        self.assertEqual(names(), ["own:small", "own:big", "twin:small"])
        self.assertEqual(names({"own"}), ["own:small", "own:big"])
        self.assertEqual(names(tiers={3, 4}), ["own:big", "twin:small"])
        self.assertEqual(names(local=True), ["own:small", "twin:small"])
        self.assertEqual(names(bench=True), ["own:big"])
        self.assertEqual(names(pattern="^sm"), ["own:small", "twin:small"])


class CiMatrix(TempRepo):
    def setUp(self):
        super().setUp()
        self.write("own", GOOD, {**GOOD, "name": "big", "tier": 4, "seconds": 1500},
                   {**GOOD, "name": "big2", "model": "big", "tier": 4, "seconds": 1000},
                   {**GOOD, "name": "big3", "model": "big", "tier": 4},
                   {**GOOD, "name": "hand", "model": "big", "tier": 4, "test": "own.txt"},
                   {**GOOD, "name": "broken", "model": "big", "tier": 4, "status": "unsupported", "stage": "export",
                    "diagnostic": "d"},
                   {**GOOD, "name": "huge", "model": "big", "tier": 5, "local": False},
                   {**GOOD, "name": "huge2", "model": "big", "tier": 5, "local": False, "seconds": 10})
        self.write("twin", {**GOOD, "tier": 3}, {**GOOD, "name": "big", "tier": 4})

    @staticmethod
    def brief(jobs):
        return [(j["frontend"], j["tiers"], j["shard"], j["filter"], j["seconds"]) for j in jobs]

    def test_shards_by_seconds(self):
        """At most 40 minutes a job, an unmeasured test counts 600 s; neither hand-written nor unsupported ones."""
        self.assertEqual(self.brief(self.matrix("schedule")), [
            ("own", "4", "1/2", r"zoo/own/(big3_own|big_own)\.test$", 2100),
            ("own", "4", "2/2", r"zoo/own/(big2_own)\.test$", 1000),
            ("twin", "4", "1/1", r"zoo/twin/(big_twin)\.test$", 600)])
        self.assertEqual(self.matrix("schedule")[0]["requirements"], "own.txt")

    def test_a_filter_selects_only_its_tests(self):
        job = self.matrix("schedule")[1]
        names = [f"DHIR :: linalg/zoo/{x}.test" for x in ("own/big2_own", "own/big2_own_hetero", "own/xbig2_own",
                                                          "twin/big2_own")]
        self.assertEqual([bool(re.search(job["filter"], n)) for n in names], [True, False, False, False])

    def test_every_mpi(self):
        """Both run the same shards; the id is unique, and an artifact can have it as its name."""
        jobs = self.matrix("schedule", mpis=["openmpi", "mpich"])
        self.assertEqual([j["id"] for j in jobs if j["frontend"] == "own"],
                         ["own-tier4-1of2-openmpi", "own-tier4-1of2-mpich", "own-tier4-2of2-openmpi",
                          "own-tier4-2of2-mpich"])
        one, other = ([{**j, "id": "", "mpi": ""} for j in jobs if j["mpi"] == mpi] for mpi in ("openmpi", "mpich"))
        self.assertEqual(one, other)

    def test_hetero(self):
        self.write("own", {**GOOD, "hetero": True}, {**GOOD, "name": "big", "tier": 4, "hetero": True},
                   {**GOOD, "name": "cpu", "model": "big", "tier": 4},
                   {**GOOD, "name": "real_size", "model": "big", "tier": 5, "local": False, "hetero": True})
        jobs = self.matrix("schedule", hetero=True)
        self.assertEqual([(j["id"], j["filter"]) for j in jobs],
                         [("own-tier2-1of1-mpich-gpu-mock", r"zoo/own/(small_own)_hetero\.test$"),
                          ("own-tier4-1of1-mpich-gpu-mock", r"zoo/own/(big_own)_hetero\.test$")])
        self.assertEqual([j["tiers"] for j in self.matrix("workflow_dispatch", hetero=True, tiers={4})], ["4"])
        self.assertEqual(self.matrix("pull_request", changed=["frontends/own/export.py"], hetero=True), [])

    def test_python(self):
        """The jobs name the interpreter a frontend asks for."""
        self.edit("own", "", 'python = "venv2"\n')
        self.write("own", {**GOOD, "tier": 4, "bench": True})
        self.assertEqual([j["python"] for j in self.matrix("schedule") if j["frontend"] == "own"], ["venv2"])
        self.assertEqual([j["python"] for j in manifest.bench_matrix(frontends.discover(self.root), self.load())],
                         ["venv2"])

    def test_downloads(self):
        """The digest changes with the files of a job's tests, and only with them."""
        def digest(*files):
            self.write("files", *({**{k: v for k, v in GOOD.items() if k != "model"}, "name": f"f{i}", "tier": 4,
                                   "url": "https://example.org/f", "revision": "r", "sha256": sha * 64}
                                  for i, sha in enumerate(files)))
            return [j["downloads"] for j in self.matrix("schedule") if j["frontend"] == "files"]

        self.assertEqual({j["downloads"] for j in self.matrix("schedule")}, {""})
        self.assertRegex(digest("a")[0], r"^[0-9a-f]{16}$")
        self.assertEqual(digest("a", "b"), digest("b", "a"))
        self.assertNotEqual(digest("a"), digest("b"))

    def test_bench_jobs(self):
        """Frontends of the same models share a job if they have the same requirements."""
        def jobs(**kwargs):
            return manifest.bench_matrix(frontends.discover(self.root), self.load(), **kwargs)

        self.assertEqual(jobs(), [])
        self.write("own", {**GOOD, "bench": True})
        self.write("twin", {**GOOD, "bench": True}, {**GOOD, "name": "big", "bench": True, "status": "unsupported",
                                                     "stage": "export", "diagnostic": "d"})
        self.assertEqual([(j["id"], j["frontends"], j["requirements"]) for j in jobs()],
                         [("own-own", "own", "own.txt"), ("own-twin", "twin", "requirements.txt")])
        self.edit("twin", "requirements.txt", "own.txt")
        self.assertEqual(jobs(), [{"id": "own", "frontends": "own twin", "requirements": "own.txt",
                                   "python": "default", "downloads": ""}])
        self.assertEqual([j["frontends"] for j in jobs(only={"twin"})], ["twin"])
        self.write("files", {**GOOD, "bench": True, "url": "https://example.org/a", "revision": "abc",
                             "sha256": "0" * 64})
        by_hand = {j["frontend"]: j["downloads"] for j in self.matrix("workflow_dispatch", only={"files"}, tiers={2})}
        self.assertTrue(by_hand["files"])
        self.assertEqual([j["downloads"] for j in jobs()], [by_hand["files"], ""])

    def test_unsupported_matrix(self):
        """Only the unsupported models that fit a small machine; one job for each Python environment."""
        def jobs(**kwargs):
            return manifest.unsupported_matrix(frontends.discover(self.root), self.load(), **kwargs)

        broken = {**GOOD, "name": "big", "status": "unsupported", "stage": "export", "diagnostic": "d"}
        self.write("own", GOOD)
        self.write("twin", GOOD, {**broken, "local": False})
        self.assertEqual(jobs(), [])
        self.write("own", GOOD, broken)
        self.write("twin", broken)
        self.assertEqual([(j["id"], j["frontends"], j["requirements"]) for j in jobs()],
                         [("own", "own", "own.txt"), ("twin", "twin", "requirements.txt")])
        self.edit("twin", "requirements.txt", "own.txt")
        self.assertEqual(jobs(), [{"id": "own-twin", "frontends": "own twin", "requirements": "own.txt",
                                   "python": "default"}])
        self.assertEqual([j["frontends"] for j in jobs(only={"twin"})], ["twin"])

    def test_tier_5_only_by_hand_one_test_a_job(self):
        jobs = self.matrix("workflow_dispatch", tiers={5})
        self.assertEqual([(j["shard"], j["tests"]) for j in jobs], [("1/2", 1), ("2/2", 1)])

    def test_dispatch_filters(self):
        self.assertEqual(self.brief(self.matrix("workflow_dispatch", only={"own"}, tiers={2, 4}, pattern="small|big2")),
                         [("own", "2", "1/1", r"zoo/own/(small_own)\.test$", 600),
                          ("own", "4", "1/1", r"zoo/own/(big2_own)\.test$", 1000)])

    def test_pull_requests(self):
        light = [("own", "2"), ("twin", "3")]
        (self.repo / "own.txt").write_text("a==1\n  -r sub/more.txt  # and these\n")
        (self.repo / "sub").mkdir()
        (self.repo / "sub" / "more.txt").write_text("-c limits.txt\n-r ../own.txt\n")
        (self.repo / "sub" / "limits.txt").write_text("")
        (self.repo / "own-no-deps.txt").write_text("b==1\n")
        self.edit("twin", "", 'uses = ["frontends/files/export.py"]\n')
        for changed, heavy in (([], set()), (["main.cc"], set()), (["frontends/own/README.md"], set()),
                               (["frontends/twin/export.py"], {"twin"}), (["frontends/files/export.py"], {"twin"}),
                               (["tests/linalg/zoo/own/a.test"], {"own"}),
                               (["own.txt"], {"own"}), (["sub/more.txt"], {"own"}), (["sub/limits.txt"], {"own"}),
                               (["own-no-deps.txt"], {"own"}),
                               (["frontends/own/models.py"], {"own", "twin"}), (["frontends/own/models.toml"], {"own"}),
                               (["frontends/common/artifacts.py"], {"own", "twin"}),
                               (["tests/lit.cfg.py"], {"own", "twin"}), (["tests/tools/env.sh"], {"own", "twin"}),
                               (["tests/configs/system_config_4_cpu.json"], {"own", "twin"}),
                               ([".github/workflows/frontend-tests.yml"], {"own", "twin"}),
                               ([".github/actions/x/action.yml"], {"own", "twin"})):
            with self.subTest(changed=changed):
                jobs = [(j["frontend"], j["tiers"]) for j in self.matrix("pull_request", changed=changed)]
                self.assertEqual([j for j in jobs if j[1] != "4"], light)
                self.assertEqual({fe for fe, tiers in jobs if tiers == "4"}, heavy)


class CommandLine(TempRepo):
    def main(self, *args, stdin=""):
        """What manifest.py prints, about the small repository if it has models, else about this one."""
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", ["manifest.py", *args]), mock.patch.object(sys, "stdin", io.StringIO(stdin)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                manifest.main()
            except SystemExit as e:
                raise SystemExit(err.getvalue() if e.code == 2 else e.code) from None
        return out.getvalue()

    def small_repository(self):
        """Has main() read the small repository."""
        self.write("own", GOOD, {**GOOD, "name": "big", "tier": 4, "seconds": 1500},
                   {**GOOD, "name": "big2", "model": "big", "tier": 4, "seconds": 1000})
        self.write("twin", {**GOOD, "tier": 4})
        registry, models = frontends.discover(self.root), self.load()
        for module, function, result in ((frontends, "discover", registry), (manifest, "load", models)):
            patch = mock.patch.object(module, function, lambda *_, result=result: result)
            patch.start()
            self.addCleanup(patch.stop)

    def test_commands(self):
        self.assertRegex(self.main("check"), r"^\d+ models in \d+ frontends\n$")
        table = self.main("list", "--frontend", "onnx", "--tier", "3")
        self.assertRegex(table, r"\| onnx \| resnet18 \| 3 \| .* \| tests/linalg/models/resnet18_onnx\.test \|\n")
        self.assertNotIn("| torch |", table)
        plan = json.loads(self.main("ci-matrix", "--event", "pull_request", "--changed-files", "-", stdin="main.cc\n"))
        self.assertLessEqual({t for j in plan for t in j["tiers"].split(",")}, {"2", "3"})
        jobs = json.loads(self.main("ci-matrix", "--event", "schedule", "--hetero", "--mpi", "mpich"))
        self.assertEqual({j["mpi"] for j in jobs}, {"mpich"})
        self.assertIn("torch", [fe for j in json.loads(self.main("bench-matrix")) for fe in j["frontends"].split()])

    def test_ci_matrix(self):
        """The options that the workflow passes."""
        self.small_repository()

        def plan(*args, **kwargs):
            return [(j["frontend"], j["tiers"], j["shard"], j["tests"])
                    for j in json.loads(self.main("ci-matrix", "--mpi=mpich", *args, **kwargs))]

        changed = self.repo / "changed"
        changed.write_text("main.cc\nfrontends/twin/export.py\n")
        pull_request = ["--event", "pull_request", "--frontends=", "--filter="]
        jobs = [("own", "2", "1/1", 1), ("twin", "4", "1/1", 1)]
        self.assertEqual(plan(*pull_request, "--changed-files", str(changed)), jobs)
        self.assertEqual(plan(*pull_request, "--changed-files", "-", stdin=changed.read_text()), jobs)
        self.assertEqual(plan(*pull_request, "--changed-files", "-"), jobs[:1])
        self.assertEqual(plan("--event", "workflow_dispatch", "--frontends=own", "--tiers=2,4", "--filter=small|big2"),
                         [("own", "2", "1/1", 1), ("own", "4", "1/1", 1)])
        self.assertEqual(plan("--event", "schedule", "--frontends=own"), [("own", "4", "1/2", 1), ("own", "4", "2/2", 1)])
        self.assertEqual(plan("--event", "schedule", "--frontends=own", "--max-minutes=60"), [("own", "4", "1/1", 2)])

    def test_options_of_a_pull_request(self):
        for args, message in (([], "needs --changed-files"),
                              (["--changed-files", "-", "--tiers=4"], "--tiers is not for a pull_request")):
            with self.assertRaisesRegex(SystemExit, message):
                self.main("ci-matrix", "--event", "pull_request", *args)

    def test_unknown_frontend(self):
        with self.assertRaisesRegex(SystemExit, "manifest.py: error: unknown frontend 'tourch'; known: .*torch"):
            self.main("list", "--frontend", "tourch")


if __name__ == "__main__":
    unittest.main()
