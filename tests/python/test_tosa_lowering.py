"""frontends/tosa/export.py names the op it cannot lower, whichever of its two steps meets it."""
import importlib.util
import pathlib
import unittest

import torch
from torch_mlir import fx
from torch_mlir.ir import Context, Module

REPO = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("tosa_export", REPO / "frontends" / "tosa" / "export.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class Atan2(torch.nn.Module):
    def forward(self, x):
        return torch.atan2(x, x + 1)


class Errors(unittest.TestCase):
    def test_torch_op_without_a_tosa_lowering(self):
        module = fx.export_and_import(Atan2(), torch.rand(6, 8), output_type="torch")
        with self.assertRaises(Exception) as cm:
            export.run_passes(module, export.TO_TOSA)
        self.assertRegex(export.first_error(str(cm.exception)), r"^failed to legalize operation 'torch\.aten\.atan2'")

    def test_tosa_op_without_a_linalg_lowering(self):
        with Context():
            module = Module.parse("""
                func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {
                  %0 = tosa.custom %x {operator_name = "a", domain_name = "b", implementation_attrs = "c"}
                      : (tensor<4xf32>) -> tensor<4xf32>
                  return %0 : tensor<4xf32>
                }""")
            with self.assertRaises(Exception) as cm:
                export.to_linalg(module)
        self.assertRegex(export.first_error(str(cm.exception)), r"^failed to legalize operation 'tosa\.custom'")

    def test_op_left_although_the_passes_succeed(self):
        with Context():
            module = Module.parse("""
                func.func @f() -> !tosa.shape<2> {
                  %0 = tosa.const_shape {values = dense<[6, 8]> : tensor<2xindex>} : () -> !tosa.shape<2>
                  return %0 : !tosa.shape<2>
                }""")
            with self.assertRaisesRegex(ValueError, r"tosa\.const_shape is left"):
                export.to_linalg(module)


if __name__ == "__main__":
    unittest.main()
