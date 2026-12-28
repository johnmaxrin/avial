"""frontends/common/conformance.py without MPI or a model: first_reason, and how main() turns the result of each
step into a row of the table, a status and its exit status. Its `run` is replaced by one that answers for the
exporter, emit_driver.py and build_and_run_mpi.sh."""
import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "frontends" / "common"))
import conformance  # noqa: E402

HEADER = ["| model | frontend | np | status | max abs diff | seconds | reason |", "|---|---|---|---|---|---|---|"]


class FirstReason(unittest.TestCase):
    def test_first_line_that_names_an_error(self):
        self.assertEqual(conformance.first_reason("a\nb: error: boom\nc FAIL"), "b: error: boom")
        self.assertEqual(conformance.first_reason("  output 0: mismatch at 3  "), "output 0: mismatch at 3")
        self.assertEqual(conformance.first_reason("Assertion failed\nerror: later"), "Assertion failed")
        for word in ("cannot open x", "FAIL", "mpicc: not found"):
            with self.subTest(word=word):
                self.assertEqual(conformance.first_reason(f"ok\n{word}\nlast"), word)

    def test_else_the_last_line(self):
        self.assertEqual(conformance.first_reason("a\n\nlast line  \n\n"), "last line")
        self.assertEqual(conformance.first_reason(""), "")

    def test_a_timeout_before_anything_the_step_printed(self):
        self.assertEqual(conformance.first_reason("timed out after 9s\nerror: x\nUserWarning: y"), "timed out after 9s")

    def test_at_most_160_characters(self):
        self.assertEqual(conformance.first_reason("x" * 300), "x" * 160)
        self.assertEqual(conformance.first_reason("error: " + "y" * 300), ("error: " + "y" * 300)[:160])


class Steps:
    """Stands in for conformance.run. export: (exit code, output) of the exporter, which writes NAME.json when it
    succeeds; driver: the same for emit_driver.py; runs: rank count -> (exit code, output) of build_and_run_mpi.sh."""

    def __init__(self, export=(0, ""), driver=(0, ""), runs=None):
        self.export, self.driver, self.runs = export, driver, runs or {}
        self.commands = []

    def __call__(self, cmd, timeout, env=None):
        self.commands.append(cmd)
        if cmd[1].endswith("export.py"):
            rc, out = self.export
            if rc == 0:
                out_dir = pathlib.Path(cmd[cmd.index("--out") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                model = cmd[cmd.index("--model") + 1]
                (out_dir / f"{model}.json").write_text(json.dumps({"function": f"{model}_fn"}))
            return rc, out, 2.0
        if cmd[1].endswith("emit_driver.py"):
            return (*self.driver, 0.5)
        np = cmd[cmd.index("--np") + 1]
        return (*self.runs[np], 3.0)


class Main(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def conformance(self, steps, *args):
        """(exit status, lines printed) of conformance.py --work WORK ARGS."""
        out = io.StringIO()
        argv = ["conformance.py", "--work", str(self.work), *args]
        with mock.patch.object(conformance, "run", steps), mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            conformance.main()
        return e.exception.code, out.getvalue().splitlines()

    def test_pass_fail_timeout_and_unchecked(self):
        steps = Steps(runs={
            "1": (0, "output 0: max abs diff 1e-06\nPASS\n"),
            "2": (1, "output 0: max abs diff 0.5\noutput 0: mismatch | at 3\nFAIL\n"),
            "3": (None, "timed out after 900s\n"),
            "4": (0, "MOCK-GPU-DONE\noutput 0: max abs diff 7\n"),
        })
        report = self.work / "report.md"
        code, lines = self.conformance(steps, "--models", "mlp", "--np", "1,2,3,4", "--report", str(report))
        self.assertEqual(code, 1)
        self.assertEqual(lines, HEADER + [
            "| mlp | torch | 1 | PASS | 1e-06 | 3.0 |  |",
            "| mlp | torch | 2 | FAIL | 0.5 | 3.0 | output 0: mismatch \\| at 3 |",
            "| mlp | torch | 3 | TIMEOUT |  | 3.0 | timed out after 900s |",
            "| mlp | torch | 4 | UNCHECKED |  | 3.0 | mock GPU runtime: kernels did not run |",
        ])
        self.assertEqual(report.read_text().splitlines(), lines)

    def test_commands(self):
        steps = Steps(runs={"2": (0, "PASS\n")})
        config = self.work / "c.json"
        self.conformance(steps, "--models", "mlp", "--np", "2", "--frontend", "onnx", "--config", str(config))
        export, driver, build = steps.commands
        out = self.work / "onnx" / "mlp"
        self.assertEqual(export[1:], [str(REPO / "frontends" / "onnx" / "export.py"), "--model", "mlp", "--out",
                                      str(out)])
        self.assertEqual(driver[2:], [str(out / "mlp.mlir"), "--function", "mlp_fn", "-o", str(out / "mlp_driver.c")])
        self.assertEqual(build, ["bash", str(conformance.RUN_MPI), str(out / "mlp.mlir"), "--driver",
                                 str(out / "mlp_driver.c"), "--np", "2", "--config", str(config), "--",
                                 str(out / "mlp")])

    def test_passes_and_unchecked_runs_exit_0(self):
        steps = Steps(runs={"1": (0, "PASS\n"), "2": (0, "MOCK-GPU-DONE\n")})
        code, lines = self.conformance(steps, "--models", "mlp,resnet18", "--np", "1,2")
        self.assertEqual(code, 0)
        self.assertEqual([line.split(" | ")[3] for line in lines[2:]], ["PASS", "UNCHECKED", "PASS", "UNCHECKED"])

    def test_export_and_driver_failures(self):
        for steps, status in ((Steps(export=(1, "x\nerror: no model named mlp\n")), "EXPORT FAILED"),
                              (Steps(export=(None, "timed out after 900s\n")), "EXPORT TIMEOUT"),
                              (Steps(driver=(1, "emit_driver.py: error: @mlp returns nothing to check\n")),
                               "DRIVER FAILED")):
            with self.subTest(status=status):
                code, lines = self.conformance(steps, "--models", "mlp", "--np", "1,2")
                self.assertEqual(code, 1)
                self.assertEqual(len(lines), 3, "one row for the model, not one per rank count")
                self.assertTrue(lines[2].startswith(f"| mlp | torch | - | {status} |"), lines[2])
                self.assertIn("error" if status != "EXPORT TIMEOUT" else "timed out", lines[2])


if __name__ == "__main__":
    unittest.main()
