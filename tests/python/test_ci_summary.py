"""frontends/common/ci_summary.py: the table of the CI jobs' results, from what lit's --output writes."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "common" / "ci_summary.py"


class CiSummary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def lit_output(self, job, *tests):
        (self.dir / f"{job}.json").write_text(json.dumps({"__version__": [23, 1, 8], "elapsed": 9, "tests": [
            {"code": code, "elapsed": elapsed, "name": f"DHIR :: linalg/zoo/{name}.test", "output": ""}
            for name, code, elapsed in tests]}))

    def summary(self, *plans, errors=()):
        """The lines printed; errors are what the script must report on stderr, and then it must fail."""
        jobs = self.dir / "jobs"
        jobs.write_text("\n".join(json.dumps([{"id": i, "tests": n} for i, n in plan]) for plan in plans))
        r = subprocess.run([sys.executable, str(SCRIPT), "--jobs", str(jobs), str(self.dir)], capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.stderr.splitlines(), [f"ci_summary.py: error: {e}" for e in errors])
        self.assertEqual(r.returncode, 1 if errors else 0)
        return r.stdout.splitlines()

    def test_every_job_has_a_line(self):
        self.lit_output("a", ("own/x", "PASS", 60.0), ("own/y", "XFAIL", 120.0))
        self.lit_output("b", ("own/x", "FAIL", 6.0), ("own/z", "UNSUPPORTED", None), ("own/y", "TIMEOUT", 0.0))
        out = self.summary([("a", 2), ("b", 3)])
        self.assertEqual(out[2:4], ["| a | 2 | 2 | 0 | 0 | 3.0 | zoo/own/y.test (120 s) |",
                                    "| b | 3 | 0 | 2 | 1 | 0.1 | zoo/own/x.test (6 s) |"])
        self.assertEqual([line for line in out if line.startswith("- ")],
                         ["- zoo/own/x.test: FAIL in b", "- zoo/own/y.test: TIMEOUT in b",
                          "- zoo/own/z.test: UNSUPPORTED in b"])

    def test_tests_that_did_not_run(self):
        """A job that ran fewer tests than planned may have ended well, so this must not."""
        self.lit_output("few", ("own/x", "PASS", 60.0))
        for name, text in (("cut", "{"), ("list", "[]"), ("strings", '{"tests": ["x"]}')):
            (self.dir / f"{name}.json").write_text(text)
        unreadable = [(name, "its results cannot be read") for name in ("cut", "list", "strings")]
        missing = ("gone", "no results: the job stopped before its tests ended")
        out = self.summary([("few", 3), ("cut", 1), ("list", 1), ("strings", 1)], [("gone", 1)], errors=[
            "few ran 1 of 3 planned tests", *(f"{name}: {why}" for name, why in [*unreadable, missing])])
        self.assertEqual(out[2:], ["| few | 1 of 3 | 1 | 0 | 0 | 1.0 | zoo/own/x.test (60 s) |",
                                   *(f"| {name} | 1 | - | - | - | - | {why} |" for name, why in [*unreadable, missing])])

    def test_nothing_planned(self):
        self.assertEqual(self.summary([], []), ["No generated test to run."])


if __name__ == "__main__":
    unittest.main()
