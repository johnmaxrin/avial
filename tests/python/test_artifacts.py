"""frontends/common/artifacts.py: an export that dies part-way must not pass for the previous one."""
import pathlib
import sys
import tempfile
import unittest

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "frontends" / "common"))
import artifacts  # noqa: E402


class Killed(Exception):
    pass


class DiesWhileWritten(np.ndarray):
    """An input whose file cannot be written, as when the exporter is killed or the disk fills up."""

    def tofile(self, *args, **kwargs):
        raise Killed("killed while writing NAME.in0.bin")


class InterruptedExport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.tmp.name)
        self.x = np.arange(12, dtype=np.float32).reshape(3, 4)
        artifacts.write(self.out, "m", "// export K1\n", [self.x], [self.x * 2], "K1")

    def tearDown(self):
        self.tmp.cleanup()

    def test_complete_export_is_current(self):
        self.assertTrue(artifacts.is_current(self.out, "m", "K1"))
        artifacts.write(self.out, "m", "// export K2\n", [self.x + 1], [self.x * 3], "K2")
        self.assertTrue(artifacts.is_current(self.out, "m", "K2"))
        self.assertFalse(artifacts.is_current(self.out, "m", "K1"))

    def test_interrupted_export_is_not_current(self):
        with self.assertRaises(Killed):
            artifacts.write(self.out, "m", "// export K2\n", [(self.x + 1).view(DiesWhileWritten)], [self.x * 3],
                            "K2")
        self.assertFalse(artifacts.is_current(self.out, "m", "K1"), "a mixed directory passes for export K1")
        self.assertFalse(artifacts.is_current(self.out, "m", "K2"))
        self.assertEqual(sorted(p.name for p in self.out.iterdir() if p.name.startswith(".")), [],
                         "temporary files left behind")


if __name__ == "__main__":
    unittest.main()
