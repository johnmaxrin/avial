"""conformance.py and bench.py with --from-manifest: which models, rank counts, interpreters and tolerances they take
from the manifests, and the JSON rows they write. Their `run` is replaced by one that answers for each step, so no
framework, compiler or MPI is needed."""
import contextlib
import csv
import functools
import io
import json
import os
import pathlib
import sys
import unittest
from unittest import mock

from test_manifest import GOOD, TempRepo

import bench  # noqa: E402  (test_manifest puts frontends/common on the path)
import bench_compare  # noqa: E402
import conformance  # noqa: E402
import frontends  # noqa: E402
import manifest  # noqa: E402

BENCH_OUTPUT = """output 0: max abs diff 1e-07
DHIR_PROF,rank=0,node=node0,type=CPU,wall_ms=2.0,mpi_ms=1.0
DHIR_BENCH,rank=0,mean_ms=0.5
DHIR_BENCH_MAX,iters=2,mean_ms=0.5,first_ms=3.0
PASS
"""


class FromManifest(TempRepo):
    def setUp(self):
        super().setUp()
        self.write("own", GOOD, {**GOOD, "name": "small_np3", "model": "small", "np": [3, 4]},
                   {**GOOD, "name": "big", "tier": 4, "np": [1], "local": False, "bench": True},
                   {**GOOD, "name": "broken", "model": "big", "status": "unsupported", "stage": "run",
                    "diagnostic": "d"})
        self.write("twin", {**GOOD, "tier": 3, "np": [1], "bench": True, "checks": {"rtol": 5e-4, "reason": "r"}})
        self.commands = []

    def fake_run(self, outputs, cmd, timeout, env=None):
        self.commands.append([str(c) for c in cmd])
        if cmd[1].endswith("export.py"):
            out, model = pathlib.Path(cmd[cmd.index("--out") + 1]), cmd[cmd.index("--model") + 1]
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{model}.json").write_text(json.dumps({"function": model, "inputs": [{"shape": [6, 8]}]}))
        if "--np" in cmd and "--build-only" not in cmd:  # conformance.py's compilation and run
            rc, text = outputs.get(cmd[cmd.index("--np") + 1], (0, "PASS\n"))
        elif "-np" in cmd:  # bench.py's run: by the frontend of the program and the number of threads
            rc, text = outputs.get((pathlib.Path(cmd[-1]).parts[-3], env["OMP_NUM_THREADS"]), (0, BENCH_OUTPUT))
        else:
            rc, text = 0, ""
        return rc, text, 2.0

    def main(self, tool, *args, outputs=None):
        """(exit status, lines of stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        self.commands.clear()
        with mock.patch.object(tool, "run", functools.partial(self.fake_run, outputs or {})), \
                mock.patch.object(sys, "argv", [f"{tool.__name__}.py", "--work", str(self.repo / "work"), *args]), \
                mock.patch.object(manifest, "runs", functools.partial(manifest.runs, root=self.root)), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
            tool.main()
        return e.exception.code, out.getvalue().splitlines(), err.getvalue()

    def conformance(self, *args, **kwargs):
        """The (model, frontend, np, status) of each row."""
        code, lines, err = self.main(conformance, "--from-manifest", *args, **kwargs)
        self.assertNotIn("error:", err)
        return [tuple(line.strip("| ").split(" | ")[:4]) for line in lines[2:]]

    def test_entries(self):
        """Every passing entry; the two of `small` are one model with the rank counts of both."""
        self.assertEqual(self.conformance(), [("small", "own", "3", "PASS"), ("small", "own", "4", "PASS"),
                                              ("big", "own", "1", "PASS"), ("small", "twin", "1", "PASS")])
        self.assertEqual(sum(c[1].endswith("export.py") for c in self.commands), 3)

    def test_filters(self):
        for args, rows in ((["--frontend", "twin"], [("small", "twin", "1")]),
                           (["--tier", "3,4"], [("big", "own", "1"), ("small", "twin", "1")]),
                           (["--local-only", "--frontend", "own"], [("small", "own", "3"), ("small", "own", "4")]),
                           (["--filter", "np3|big"], [("small", "own", "3"), ("small", "own", "4"),
                                                      ("big", "own", "1")]),
                           (["--filter", "big", "--np", "2,8"], [("big", "own", "2"), ("big", "own", "8")])):
            with self.subTest(args=args):
                self.assertEqual([row[:3] for row in self.conformance(*args)], rows)

    def test_bad_options(self):
        for args, message in ((["--from-manifest", "--models", "small"], "--models and --from-manifest exclude"),
                              (["--models", "small", "--tier", "2"], "need --from-manifest"),
                              (["--models", "small", "--local-only"], "need --from-manifest"),
                              (["--from-manifest", "--tier", "9"], "'9' is not a comma-separated list of tiers"),
                              (["--from-manifest", "--filter", "("], "is not a regular expression"),
                              (["--from-manifest", "--filter", "nothing"], "no model of the manifests matches"),
                              (["--from-manifest", "--filter", "broken"],
                               "only unsupported models of the manifests match: own broken (run)"),
                              (["--from-manifest", "--frontend", "none"], "unknown frontend 'none'; known: files"),
                              ([], "the following arguments are required: --models")):
            for tool, more in ((conformance, []), (bench, ["--out", str(self.repo / "out")])):
                with self.subTest(args=args, tool=tool.__name__):
                    code, _, err = self.main(tool, *args, *more)
                    self.assertEqual((code, self.commands), (2, []))
                    self.assertIn(message, err)

    def test_unsupported_models_are_named(self):
        _, _, err = self.main(conformance, "--from-manifest")
        self.assertEqual(err, "conformance.py: leaving out unsupported models: own broken (run)\n")
        _, _, err = self.main(conformance, "--from-manifest", "--frontend", "twin")
        self.assertEqual(err, "")

    def test_unsupported(self):
        """The unsupported models alone, which must fail as their entries say."""
        self.write("own", GOOD, {**GOOD, "name": "broken", "model": "big", "np": [3, 4], "status": "unsupported",
                                 "stage": "run", "diagnostic": "no lowering of 'x'"})
        report = self.repo / "r.md"
        for text, status, reason in (((1, "error: no lowering of 'x' (yet)\n"), "UNSUPPORTED", "error: no lowering of"),
                                     ((1, "error: another\n"), "CHANGED", "FAIL: error: another; recorded as: run: no l"),
                                     ((0, "no lowering of 'x'\nPASS\n"), "CHANGED", "PASS; recorded as: run: no low"),
                                     ((0, "no lowering of 'x'\nMOCK-GPU-DONE\n"), "CHANGED", "UNCHECKED: mock GPU"),
                                     ((None, "timed out after 9s\n"), "INCONCLUSIVE", "TIMEOUT: timed out after 9s"),
                                     ((137, "line 3: 77 Killed  dhir-opt\n"), "INCONCLUSIVE", "FAIL: line 3: 77 Killed")):
            with self.subTest(text=text):
                code, _, _ = self.main(conformance, "--from-manifest", "--unsupported", "--report", str(report),
                                       outputs={"3": text, "4": text})
                rows = json.loads(report.with_suffix(".json").read_text())
                self.assertEqual([(r["model"], r["np"], r["status"]) for r in rows],
                                 [("big", 3, status), ("big", 4, status)])
                self.assertTrue(rows[0]["reason"].startswith(reason), rows[0])
                self.assertEqual(code, 0 if status == "UNSUPPORTED" else 1)
        self.write("own", {**GOOD, "status": "unsupported", "stage": "export", "diagnostic": "no lowering"})
        code, lines, _ = self.main(conformance, "--from-manifest", "--unsupported", outputs={"4": (1, "no lowering\n")})
        self.assertIn("| CHANGED |", lines[2], "it failed after the export")
        self.write("own", {**GOOD, "status": "unsupported", "stage": "mock GPU", "diagnostic": "no kernel"})
        for text, status in (((0, "PASS\n"), "INCONCLUSIVE"), ((0, "MOCK-GPU-DONE\n"), "CHANGED"),
                             ((1, "error: no kernel\n"), "UNSUPPORTED")):
            _, lines, _ = self.main(conformance, "--from-manifest", "--unsupported", outputs={"4": text})
            self.assertIn(f"| {status} |", lines[2])
        for args, message in ((["--from-manifest", "--frontend", "twin"], "no unsupported model of the manifests matches"),
                              (["--models", "small"], "need --from-manifest")):
            code, _, err = self.main(conformance, "--unsupported", *args)
            self.assertEqual(code, 2)
            self.assertIn(message, err)

    def test_bad_manifest(self):
        self.write("own", {**GOOD, "tier": 9})
        code, _, err = self.main(conformance, "--from-manifest", "--frontend", "twin")
        self.assertEqual(code, 2)
        self.assertIn("frontends/own/models.toml: model small: tier is 9", err)

    def test_interpreter(self):
        self.edit("twin", "", 'python = "venv2"\n')
        python = self.repo / "python2"
        python.write_text("#!/bin/sh\n")
        python.chmod(0o755)
        with mock.patch.dict(os.environ, {"DHIR_PYTHON_VENV2": str(python)}):
            self.conformance()
        exports = {c[1].split("/")[-2]: c[0] for c in self.commands if c[1].endswith("export.py")}
        self.assertEqual(exports, {"own": sys.executable, "twin": str(python)})
        with mock.patch.dict(os.environ):
            os.environ.pop("DHIR_PYTHON_VENV2", None)
            code, _, err = self.main(conformance, "--from-manifest")
            self.assertEqual(code, 2)
            self.assertIn("set DHIR_PYTHON_VENV2 to its interpreter", err)
            self.assertEqual(len(self.conformance("--frontend", "own")), 3, "other frontends do not need it")

    def tolerances(self):
        """{frontend: the arguments after the function's name with which its driver was made}."""
        return {c[2].split("/")[-3]: c[c.index("--function") + 2:c.index("-o")]
                for c in self.commands if c[1].endswith("emit_driver.py")}

    def test_tolerances(self):
        """Those given on the command line come after the entry's, so they count (argparse keeps the last)."""
        self.write("twin", {**GOOD, "checks": {"rtol": 5e-4, "atol": 2e-4, "reason": "r"}})
        self.conformance()
        entry = ["--rtol", "0.0005", "--atol", "0.0002"]
        self.assertEqual(self.tolerances(), {"own": [], "twin": entry})
        self.conformance("--rtol", "0.25", "--atol", "0.5")
        given = ["--rtol", "0.25", "--atol", "0.5"]
        self.assertEqual(self.tolerances(), {"own": given, "twin": entry + given})
        self.conformance("--rtol", "0.25")
        self.assertEqual(self.tolerances(), {"own": given[:2], "twin": entry + given[:2]})

    def test_conformance_json(self):
        report = self.repo / "r.md"
        outputs = {"3": (1, "output 0: max abs diff 0.5\noutput 1: max abs diff 2\nmismatch | here\n"),
                   "4": (1, "output 0: max abs diff 1e-07\noutput 1: max abs diff nan\nFAIL\n")}
        code, lines, _ = self.main(conformance, "--from-manifest", "--filter", "np3", "--report", str(report),
                                   outputs=outputs)
        self.assertEqual(code, 1)
        self.assertEqual(report.read_text().splitlines(), lines)
        row = {"frontend": "own", "model": "small", "status": "FAIL", "seconds": 2.0}
        self.assertEqual(json.loads((self.repo / "r.json").read_text()), [
            {**row, "np": 3, "diff": 2.0, "reason": "mismatch | here"},
            {**row, "np": 4, "diff": "nan", "reason": "FAIL"}])

    def test_worst_diff(self):
        for diffs, worst in (([], None), (["1e-07", "0.5"], 0.5), (["0.5", "nan", "inf"], "nan"), (["0", "inf"], "inf")):
            self.assertEqual(manifest.worst_diff(diffs), worst)

    def test_no_json_without_from_manifest(self):
        self.main(conformance, "--frontend", "own", "--models", "small", "--report", str(self.repo / "r.md"))
        self.assertTrue((self.repo / "r.md").exists())
        self.assertFalse((self.repo / "r.json").exists())
        code, _, err = self.main(conformance, "--from-manifest", "--report", str(self.repo / "r.json"))
        self.assertEqual(code, 2)
        self.assertIn("--report is the Markdown file", err)

    def bench(self, *args, outputs=None):
        """(exit status, summary.json or None) of bench.py."""
        out = self.repo / "out"
        with mock.patch.object(bench, "mpi_info", lambda: ("openmpi", "mpirun", "x")), \
                mock.patch.object(bench, "kernel_flags", lambda flag: "-O2"):
            code, _, _ = self.main(bench, "--out", str(out), "--cache", str(self.repo / "cache"), *args, outputs=outputs)
        file = out / "summary.json"
        return code, json.loads(file.read_text()) if file.exists() else None

    def summary(self):
        """The rows of bench.py's summary.csv."""
        with (self.repo / "out" / "summary.csv").open(newline="") as f:
            return list(csv.DictReader(f))

    def test_bench(self):
        code, rows = self.bench("--from-manifest", "--bench-only", "--threads", "1,2")
        self.assertEqual(code, 0)
        self.assertEqual([(r["frontend"], r["model"], r["np"], r["threads"]) for r in rows],
                         [("own", "big", 1, 1), ("own", "big", 1, 2), ("twin", "small", 1, 1), ("twin", "small", 1, 2)])
        self.assertEqual(rows[0], {"frontend": "own", "model": "big", "np": 1, "threads": 1, "status": "PASS",
                                   "diff": 1e-07, "seconds": 2.0, "reason": "", "per_call_ms": 0.5,
                                   "first_call_ms": 3.0})
        exports = [c[c.index("--out") + 1] for c in self.commands if c[1].endswith("export.py")]
        self.assertEqual(exports, [str(self.repo / "cache" / "own" / "big"),
                                   str(self.repo / "cache" / "twin" / "small")])
        self.assertEqual({fe: args[4:] for fe, args in self.tolerances().items()},  # after --bench N --warmup N
                         {"own": [], "twin": ["--rtol", "0.0005"]})
        summary = (self.repo / "out" / "summary.md").read_text()
        self.assertIn("## big (own)\n", summary)
        self.assertIn("## small (twin)\n", summary)

        _, rows = self.bench("--from-manifest", "--frontend", "own", "--local-only", "--np", "1")
        self.assertEqual([(r["model"], r["np"], r["status"]) for r in rows], [("small", 1, "PASS")])

    def test_one_model_through_two_frontends(self):
        """Each has its own speedup and table, and bench_compare.py finds both in summary.csv."""
        for fe in ("own", "twin"):
            self.write(fe, {**GOOD, "np": [1], "bench": True})
        times = {("own", "1"): 4.0, ("own", "2"): 2.0, ("twin", "1"): 1.0, ("twin", "2"): 0.25}
        outputs = {run: (0, BENCH_OUTPUT.replace("iters=2,mean_ms=0.5", f"iters=2,mean_ms={ms}"))
                   for run, ms in times.items()}
        code, _ = self.bench("--from-manifest", "--bench-only", "--threads", "1,2", outputs=outputs)
        self.assertEqual(code, 0)
        self.assertEqual([(r["frontend"], r["threads"], r["speedup"]) for r in self.summary()],
                         [("own", "1", "1.00"), ("own", "2", "2.00"), ("twin", "1", "1.00"), ("twin", "2", "4.00")])
        summary = (self.repo / "out" / "summary.md").read_text()
        self.assertEqual(sum(line.startswith("| 1 |") for line in summary.splitlines()), 4)
        rows = bench_compare.compare(bench_compare.read([self.repo / "out"]), frontends.discover(self.root))["own"]
        self.assertEqual([(r["frontend"], r["threads"], r["ratio"]) for r in rows],
                         [("own", 1, 1.0), ("twin", 1, 0.25), ("own", 2, 1.0), ("twin", 2, 0.125)])

    def test_bench_failures(self):
        self.write("twin")
        code, rows = self.bench("--from-manifest", "--bench-only", "--threads", "1,2", outputs={
            ("own", "1"): (1, "output 0: max abs diff nan\nerror: a rank died\n"),
            ("own", "2"): (None, "timed out after 9s\nUserWarning: slow\n")})
        self.assertEqual(code, 1)
        self.assertEqual([(r["status"], r["diff"], r["reason"], r["per_call_ms"]) for r in rows],
                         [("FAIL", "nan", "error: a rank died", None), ("TIMEOUT", None, "timed out after 9s", None)])
        for row, reason in zip(self.summary(), ("error: a rank died", "timed out after 9s"), strict=True):
            self.assertIn(reason, row["notes"])

    def test_bench_only_needs_the_manifests(self):
        code, _, err = self.main(bench, "--out", str(self.repo / "out"), "--models", "small", "--bench-only")
        self.assertEqual(code, 2)
        self.assertIn("need --from-manifest", err)


if __name__ == "__main__":
    unittest.main()
