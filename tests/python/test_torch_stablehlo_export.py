"""frontends/torch_stablehlo/export.py, and the part of frontends/common/stablehlo_to_linalg.py that needs no
torch-mlir: the search for leftover ops, on stand-ins."""
import unittest
from unittest import mock

from exporter_stand_ins import REPO, exporter, op, run_main

export = exporter("torch_stablehlo")
lowering = export.stablehlo_to_linalg


class Leftovers(unittest.TestCase):
    def test_finds_source_ops_at_any_depth_once(self):
        inner = op("scf.if", [op("linalg.fill"), op("stablehlo.sort", [op("stablehlo.return")])], [])
        module = op("builtin.module", [op("func.func", [op("tensor.empty"), inner, op("chlo.top_k"),
                                                        op("stablehlo.sort")])])
        self.assertEqual(lowering.leftovers(module), ["stablehlo.sort", "chlo.top_k"])

    def test_accepts_what_dhir_takes(self):
        module = op("builtin.module", [op("func.func", [op("linalg.generic", [op("arith.addf")]), op("func.return")])])
        self.assertEqual(lowering.leftovers(module), [])


class Main(unittest.TestCase):
    """main(), with stand-ins for torch, torch-mlir, the models and the files it writes."""

    def export(self, name, *options, left=None, error=None):
        """What export.py --model NAME gives to sys.exit (None if it succeeds) and prints on stderr, with an op left
        after the passes or an error in them. self.written has the metadata of each artifacts.write, self.scripts the
        files that the cache key depends on, self.files those in the output directory, which began with the StableHLO of
        an older export."""
        passes = mock.patch.multiple(lowering, run_passes=mock.Mock(side_effect=error), leftovers=lambda op: left or [],
                                     import_stablehlo=lambda: None, clean=lambda module, name: None)
        code, err, seen = run_main(export, name, passes, options, files={"m.stablehlo.mlir": "old"})
        self.written, self.scripts, self.files = seen.written, seen.scripts, seen.files
        return code, err

    def test_a_change_of_the_models_makes_an_export_stale(self):
        self.assertEqual(self.export("m"), (None, ""))
        frontends = REPO / "frontends"
        self.assertLessEqual({frontends / "torch" / "models.py", frontends / "torch_stablehlo" / "export.py",
                              frontends / "common" / "stablehlo_to_linalg.py"}, set(self.scripts))

    def test_writes_the_declared_tolerances(self):
        self.export("m")
        self.assertEqual([(k["frontend"], k["rtol"]) for k in self.written], [("torch_stablehlo", 5e-4)])

    def test_keep_stablehlo(self):
        """It is written although the export is current, and also when an op has no lowering: then it is needed most."""
        self.assertEqual(self.export("m", "--keep-stablehlo", left=["stablehlo.sort"])[0], 1)
        self.assertEqual(self.files, {"m.stablehlo.mlir": "asm"})
        self.export("m")
        self.assertEqual(self.files, {})  # not that of an older export beside the new one

    def test_unknown_model(self):
        self.assertEqual(self.export("x"), ("export.py: error: unknown model 'x'; known: m", ""))
        self.assertEqual(self.written, [])

    def test_failures(self):
        """The first line names the op, which is what the tools report; the rest and the traceback follow."""
        error = RuntimeError('Failure:\nerror: "a.py":7:0: no lowering of x\nerror: "a.py":8:0: nor of y')
        for kwargs, first, more in (({"left": ["stablehlo.sort"]},
                                     "ValueError: no lowering to linalg for stablehlo.sort", "to_linalg"),
                                    ({"error": error}, "RuntimeError: no lowering of x", "nor of y")):
            with self.subTest(first=first):
                code, err = self.export("m", **kwargs)
                self.assertEqual((code, self.written), (1, []))
                self.assertTrue(err.startswith(f"export.py: error: {first}"), err)
                self.assertIn(more, err.split("\n", 1)[1])


if __name__ == "__main__":
    unittest.main()
