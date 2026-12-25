"""The exporters' reading of errors (first_error of frontends/torch/exporting.py) and the TOSA exporter's search for
leftover ops, on stand-ins: no torch needed."""
import unittest
from unittest import mock

from exporter_stand_ins import REPO, exporter, op, run_main

export = exporter("tosa")
exporting = export.exporting


class FirstError(unittest.TestCase):
    def test_the_first_diagnostic_without_its_location(self):
        text = ('Failure while executing pass pipeline:\nerror: "/a/model.py":7:0: failed to legalize operation '
                "'torch.aten.atan2'\n note: \"/a/model.py\":7:0: see current operation\nerror: \"-\":1:1: another")
        self.assertEqual(exporting.first_error(text), "failed to legalize operation 'torch.aten.atan2'")
        self.assertEqual(exporting.first_error("Failure:\nerror: unknown: no such op"), "no such op")
        nested = 'error: callsite("/a/m.py":7:0 at callsite("/a/n.py":8:0 at "/a/o.py":9:0)): failed (at x): y'
        self.assertEqual(exporting.first_error(nested), "failed (at x): y")

    def test_a_message_without_diagnostics(self):
        self.assertEqual(exporting.first_error("\n  mlp: expected output 0 is constant\nmore"),
                         "mlp: expected output 0 is constant")
        self.assertEqual(exporting.first_error(""), "no message")


class Leftover(unittest.TestCase):
    def test_finds_source_ops_at_any_depth(self):
        inner = op("scf.if", [op("linalg.fill"), op("tosa.const_shape")], [])
        module = op("builtin.module", [op("func.func", [op("tensor.empty"), inner, op("tosa.add")])])
        self.assertEqual(export.leftover(module), "tosa.const_shape")
        self.assertEqual(export.leftover(op("builtin.module", [op("torch.aten.add")])), "torch.aten.add")

    def test_accepts_what_dhir_takes(self):
        module = op("builtin.module", [op("func.func", [op("linalg.generic", [op("arith.addf")]), op("func.return")])])
        self.assertIsNone(export.leftover(module))


class Main(unittest.TestCase):
    """main(), with stand-ins for torch, torch-mlir, the models and the files it writes."""

    def export(self, name, left=None, error=None):
        """What export.py --model NAME gives to sys.exit (None if it succeeds) and prints on stderr, with an op left
        after the passes or an error in them. self.written has the metadata of each artifacts.write, self.scripts the
        files that the cache key depends on."""
        passes = mock.patch.multiple(export, run_passes=mock.Mock(side_effect=error), leftover=lambda op: left)
        code, err, seen = run_main(export, name, passes)
        self.written, self.scripts = seen.written, seen.scripts
        return code, err

    def test_a_change_of_the_models_makes_an_export_stale(self):
        self.assertEqual(self.export("m"), (None, ""))
        self.assertLessEqual({REPO / "frontends" / "torch" / "models.py", REPO / "frontends" / "tosa" / "export.py"},
                             set(self.scripts))

    def test_writes_the_declared_tolerances(self):
        self.export("m")
        self.assertEqual([(k["frontend"], k["rtol"]) for k in self.written], [("tosa", 5e-4)])

    def test_unknown_model(self):
        self.assertEqual(self.export("x"), ("export.py: error: unknown model 'x'; known: m", ""))
        self.assertEqual(self.written, [])

    def test_failures(self):
        """The first line names the op, which is what the tools report; the rest and the traceback follow."""
        error = RuntimeError('Failure:\nerror: "a.py":7:0: no lowering of x\nerror: "a.py":8:0: nor of y')
        for kwargs, first, more in (({"left": "tosa.add"}, "ValueError: tosa.add is left after the lowering", "to_linalg"),
                                    ({"error": error}, "RuntimeError: no lowering of x", "nor of y")):
            with self.subTest(first=first):
                code, err = self.export("m", **kwargs)
                self.assertEqual((code, self.written), (1, []))
                self.assertTrue(err.startswith(f"export.py: error: {first}"), err)
                self.assertIn(more, err.split("\n", 1)[1])


class Pipeline(unittest.TestCase):
    def test_dhir_opt_is_tested_with_the_same_passes(self):
        test = REPO / "tests" / "linalg" / "compile" / "tosa_to_linalg.mlir"
        self.assertIn(f"--pass-pipeline='{export.PIPELINE}'", test.read_text())


if __name__ == "__main__":
    unittest.main()
