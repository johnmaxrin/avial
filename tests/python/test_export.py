"""frontends/torch/export.py's command line. It is read before torch is imported, so these tests need no torch."""
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "torch" / "export.py"


class OutputType(unittest.TestCase):
    def test_only_linalg_is_offered(self):
        """DHIR compiles linalg; a TOSA or StableHLO export would only fail later, in dhir-opt."""
        with tempfile.TemporaryDirectory() as tmp:
            for output_type in ("tosa", "stablehlo"):
                with self.subTest(output_type=output_type):
                    r = subprocess.run([sys.executable, str(SCRIPT), "--model", "mlp", "--out", tmp, "--output-type",
                                        output_type], capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 2, r.stderr)
                    self.assertIn(f"invalid choice: '{output_type}'", r.stderr)
                    self.assertIn("linalg-on-tensors", r.stderr)


if __name__ == "__main__":
    unittest.main()
