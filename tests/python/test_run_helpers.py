"""The helpers that run a step with a timeout: conformance.run (also used by bench.py) and the Colab kit's
gpu_checks.run."""
import pathlib
import sys
import tempfile
import time
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "frontends" / "common"))
sys.path.insert(0, str(REPO / "tools" / "colab"))
import conformance  # noqa: E402
import gpu_checks  # noqa: E402

# Leaves the process group (setsid) with the output still open, as a launcher that daemonises its ranks would.
DETACHED_CHILD = ["sh", "-c", "setsid sleep 20 & sleep 60"]


class ConformanceRun(unittest.TestCase):
    def test_output_that_is_not_utf8(self):
        rc, out, _ = conformance.run(["printf", r"ok\n\377\n"], 10)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "ok\n\ufffd\n")

    def test_killed(self):
        """As the out-of-memory killer stops a program: --unsupported tells this from the recorded failure."""
        rc, out, _ = conformance.run(["sh", "-c", "echo loading; kill -9 $$"], 10)
        self.assertEqual(rc, -9)
        self.assertEqual(conformance.first_reason(out), "Killed")
        self.assertRegex(out, r"^loading\s+Killed\s*$")
        self.assertNotIn("Killed", conformance.run(["sh", "-c", "kill -6 $$"], 10)[1])

    def test_crashed(self):
        """An exporter whose C++ library crashes prints no error itself, and would fail without a reason."""
        for script, signal, reason in (("kill -11 $$", 11, "error: ended by SIGSEGV; last line: none"),
                                       ("echo LLVM ERROR: out of memory; kill -6 $$", 6,
                                        "error: ended by SIGABRT; last line: LLVM ERROR: out of memory"),
                                       ("echo error: first; echo more; kill -6 $$", 6, "error: first")):
            with self.subTest(script=script):
                rc, out, _ = conformance.run(["sh", "-c", script], 10)
                self.assertEqual((rc, conformance.first_reason(out)), (-signal, reason))

    def test_timeout_with_a_detached_descendant(self):
        start = time.monotonic()
        rc, out, _ = conformance.run(DETACHED_CHILD, timeout=1)
        self.assertIsNone(rc)
        self.assertTrue(out.startswith("timed out after 1s"), out)
        self.assertLess(time.monotonic() - start, 10)


class GpuChecksRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = pathlib.Path(self.tmp.name) / "step.log"

    def tearDown(self):
        self.tmp.cleanup()

    def test_output_that_is_not_utf8(self):
        rc, out = gpu_checks.run(["printf", r"ok\n\377\n"], self.log, 10)
        self.assertEqual((rc, out), (0, "ok\n\ufffd\n"))
        self.assertIn("ok\n\ufffd\n", self.log.read_text())

    def test_timeout_with_a_detached_descendant(self):
        start = time.monotonic()
        rc, out = gpu_checks.run(DETACHED_CHILD, self.log, timeout=1)
        self.assertIsNone(rc)
        self.assertIn("[timed out after 1s]", out)
        self.assertLess(time.monotonic() - start, 10)
        self.assertIn("[exit None", self.log.read_text())


if __name__ == "__main__":
    unittest.main()
