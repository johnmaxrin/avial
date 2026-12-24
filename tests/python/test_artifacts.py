"""frontends/common/artifacts.py: the checks of the golden outputs, the files an export leaves, the cache key, and
an export that dies part-way, which must not pass for the previous one."""
import json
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


class CheckGolden(unittest.TestCase):
    def check(self, y, **tolerances):
        artifacts.check_golden("m", 0, np.asarray(y), **tolerances)

    def rejects(self, y, message, **tolerances):
        with self.assertRaisesRegex(ValueError, message):
            self.check(y, **tolerances)

    def test_good_goldens(self):
        self.check(np.array([[0.0, 1.0, 2.0], [3.0, 5.0, 9.0]], np.float32))
        self.check(np.array([[0, 1], [1, 0], [1, 0]], np.int64))  # rows 1 and 2 may be equal
        self.check(np.array([True, False]))
        self.check(np.array([[1.0, 200.0]], np.float32))  # a single batch row
        self.check(np.array([5.0], np.float32))  # a single value
        self.check(np.zeros((0,), np.float32))

    def test_constant_outputs(self):
        self.rejects(np.zeros((2, 3), np.float32), "expected output 0 is nearly constant: it spans 0")
        self.rejects(np.array([1.0, 1.001], np.float32), "nearly constant")
        self.rejects(np.array([3, 3, 3], np.int64), "expected output 0 is constant")
        self.rejects(np.array([True, True]), "expected output 0 is constant")

    def test_spread_is_measured_in_tolerances(self):
        y = np.array([0.0, 1.0], np.float32)
        self.check(y)
        self.rejects(y, "spans 1, needs more than 10", rtol=0, atol=0.1)

    def test_rows_equal_to_row_0(self):
        self.rejects(np.array([[0.0, 5.0], [0.0, 5.0]], np.float32), "batch row 1 is within 0 of row 0")
        self.rejects(np.array([[0.0, 5.0], [7.0, 1.0], [0.0, 5.0001]], np.float32), "batch row 2 is within")
        self.rejects(np.array([[0, 1], [0, 1]], np.int64), "batch row 1 equals row 0")

    def test_non_finite_values(self):
        self.rejects(np.array([1.0, np.nan], np.float32), "expected output 0 is not finite")
        self.rejects(np.array([1.0, -np.inf], np.float64), "not finite")


class CheckMargin(unittest.TestCase):
    SCORES = np.array([[1.0, 3.0, 2.0], [5.0, 4.99, 0.0]])

    def check(self, y, margin, scores=SCORES, **kwargs):
        artifacts.check_margin("m", 1, y, scores, margin, **kwargs)

    def test_argmax(self):
        self.check(np.argmax(self.SCORES, 1), 0.001)
        with self.assertRaisesRegex(ValueError, "expected output 1: row 1: the top candidates are within 0.01"):
            self.check(np.argmax(self.SCORES, 1), 0.1)

    def test_argmin(self):
        self.check(np.argmin(self.SCORES, 1), 0.5, largest=False)
        with self.assertRaisesRegex(ValueError, "row 0: the top candidates are within 1 of each other"):
            self.check(np.argmin(self.SCORES, 1), 1.5, largest=False)

    def test_topk_compares_every_winner(self):
        scores = np.array([[9.0, 5.0, 0.0, 1.0]])
        self.check(np.argsort(-scores, 1)[:, :2], 0.5, scores)  # 9, 5, then 1
        with self.assertRaisesRegex(ValueError, "within 4 of each other"):
            self.check(np.argsort(-scores, 1)[:, :2], 4.5, scores)

    def test_other_dim(self):
        scores = np.array([[1.0, 3.0], [2.0, 0.0]])
        self.check(np.argmax(scores, 0), 0.5, scores, dim=0)
        with self.assertRaisesRegex(ValueError, "row 0: the top candidates are within 1 of each other"):
            self.check(np.argmax(scores, 0), 1.5, scores, dim=0)

    def test_indices_of_other_scores(self):
        """A wrong direction, dimension or output in the declaration."""
        scores = np.array([[9.0, 5.0, 0.0], [1.0, 2.0, 4.0], [3.0, 8.0, 6.0]])
        argmax = np.argmax(scores, 1)
        for y, kwargs, message in ((argmax, {"largest": False}, "indices of the smallest of the declared scores"),
                                   (argmax, {"dim": 0}, "indices of the largest of the declared scores along dim 0"),
                                   (np.argsort(-scores, 1)[:, 1::-1], {}, "indices of the largest"),  # second, first
                                   (scores[:, 0], {}, "does not hold indices into"),
                                   (argmax[:2], {}, "does not hold indices into"),
                                   (argmax + 1, {}, "does not hold indices into")):
            with self.subTest(y=y.tolist(), **kwargs), self.assertRaisesRegex(ValueError, message):
                self.check(y, 0.5, scores, **kwargs)
        for y in (argmax, argmax[:, None], np.argsort(-scores, 1)[:, :2], np.argsort(-scores, 1)):
            self.check(y, 0.5, scores)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = pathlib.Path(self.tmp.name)
        self.x = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.i = np.array([1, 2], np.int64)
        artifacts.write(self.out, "m", "// mlir\n", [self.x, self.i], [self.x * 2], "K", rtol=1e-3, batch=2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_files_of_an_export(self):
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ["m.cache_key", "m.expected0.bin", "m.in0.bin", "m.in1.bin", "m.json", "m.lock", "m.mlir"])
        self.assertEqual((self.out / "m.mlir").read_text(), "// mlir\n")
        self.assertEqual((self.out / "m.cache_key").read_text(), "K\n")
        np.testing.assert_array_equal(np.fromfile(self.out / "m.in0.bin", np.float32).reshape(2, 3), self.x)
        np.testing.assert_array_equal(np.fromfile(self.out / "m.in1.bin", np.int64), self.i)
        np.testing.assert_array_equal(np.fromfile(self.out / "m.expected0.bin", np.float32).reshape(2, 3), self.x * 2)
        self.assertEqual(json.loads((self.out / "m.json").read_text()), {
            "batch": 2, "function": "m", "rtol": 1e-3, "atol": 1e-4,
            "inputs": [{"shape": [2, 3], "dtype": "float32"}, {"shape": [2], "dtype": "int64"}],
            "outputs": [{"shape": [2, 3], "dtype": "float32"}]})

    def test_is_current(self):
        self.assertTrue(artifacts.is_current(self.out, "m", "K"))
        self.assertFalse(artifacts.is_current(self.out, "m", "other key"))
        self.assertFalse(artifacts.is_current(self.out, "other", "K"))

    def test_a_missing_file_is_not_current(self):
        for name in ("m.mlir", "m.in1.bin", "m.expected0.bin", "m.json", "m.cache_key"):
            with self.subTest(name=name):
                data = (self.out / name).read_bytes()
                (self.out / name).unlink()
                self.assertFalse(artifacts.is_current(self.out, "m", "K"))
                (self.out / name).write_bytes(data)
                self.assertTrue(artifacts.is_current(self.out, "m", "K"))

    def test_unreadable_json_is_not_current(self):
        (self.out / "m.json").write_text("{")
        self.assertFalse(artifacts.is_current(self.out, "m", "K"))

    def test_bad_golden_leaves_the_previous_export(self):
        with self.assertRaisesRegex(ValueError, "nearly constant"):
            artifacts.write(self.out, "m", "// new\n", [self.x], [np.zeros(3, np.float32)], "K2")
        self.assertTrue(artifacts.is_current(self.out, "m", "K"))
        self.assertEqual((self.out / "m.mlir").read_text(), "// mlir\n")

    def test_margins_are_checked(self):
        scores = np.array([[1.0, 1.05], [3.0, 0.0]], np.float32)
        with self.assertRaisesRegex(ValueError, "row 0: the top candidates are within"):
            artifacts.write(self.out, "m", "// new\n", [scores], [scores, np.argmax(scores, 1)], "K2",
                            margins={1: {"scores": scores, "margin": 0.1}})
        self.assertTrue(artifacts.is_current(self.out, "m", "K"))


class CacheKey(unittest.TestCase):
    def test_depends_on_scripts_arguments_and_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = pathlib.Path(tmp) / "export.py"
            script.write_text("a")
            key = artifacts.cache_key([script], "mlp", packages=("numpy", "no-such-package-for-dhir"))
            self.assertRegex(key, "^[0-9a-f]{64}$")
            self.assertEqual(key, artifacts.cache_key([script], "mlp", packages=("numpy", "no-such-package-for-dhir")))
            self.assertNotEqual(key, artifacts.cache_key([script], "resnet18",
                                                         packages=("numpy", "no-such-package-for-dhir")))
            self.assertNotEqual(key, artifacts.cache_key([script], "mlp", packages=("numpy",)))
            script.write_text("b")
            self.assertNotEqual(key, artifacts.cache_key([script], "mlp",
                                                         packages=("numpy", "no-such-package-for-dhir")))


if __name__ == "__main__":
    unittest.main()
