"""frontends/common/stablehlo_to_linalg.py, on modules as jax.export and torch-mlir write them, and the first step of
frontends/torch_stablehlo/export.py. JAX is not needed."""
import importlib.util
import pathlib
import unittest

import torch
from torch_mlir import fx
from torch_mlir.dialects.torch import register_dialect
from torch_mlir.ir import Context, Module

REPO = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("torch_stablehlo_export",
                                              REPO / "frontends" / "torch_stablehlo" / "export.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)
lowering = export.stablehlo_to_linalg


def lower(text, name="model"):
    """The module after its lowering, as text."""
    stablehlo = lowering.import_stablehlo()
    with Context() as context:
        stablehlo.register_dialect(context)
        module = Module.parse(text)
        lowering.to_linalg(module, name)
        return str(module)


class Lowering(unittest.TestCase):
    def test_private_functions_and_composites(self):
        """A private function, a composite of CHLO with its decomposition, JAX's attributes and the entry's name."""
        text = lower("""
            module @jit_f attributes {jax.uses_shape_polymorphism = false, mhlo.num_partitions = 1 : i32} {
              func.func public @main(%x: tensor<6x8xf32> {mhlo.sharding = "{replicated}"})
                  -> (tensor<6x8xf32> {jax.result_info = "result[0]"}) {
                %0 = call @relu(%x) : (tensor<6x8xf32>) -> tensor<6x8xf32>
                %1 = stablehlo.composite "chlo.erf" %0 {decomposition = @chlo.erf.impl, version = 1 : i32}
                    : (tensor<6x8xf32>) -> tensor<6x8xf32>
                return %1 : tensor<6x8xf32>
              }
              func.func private @relu(%x: tensor<6x8xf32>) -> tensor<6x8xf32> {
                %zero = stablehlo.constant dense<0.0> : tensor<6x8xf32>
                %0 = stablehlo.maximum %x, %zero : tensor<6x8xf32>
                return %0 : tensor<6x8xf32>
              }
              func.func private @chlo.erf.impl(%x: tensor<6x8xf32>) -> tensor<6x8xf32> {
                %0 = stablehlo.tanh %x : tensor<6x8xf32>
                return %0 : tensor<6x8xf32>
              }
            }""", "jax_mlp")
        self.assertRegex(text, r"func\.func public @jax_mlp\(%arg0: tensor<6x8xf32>\) -> tensor<6x8xf32> \{")
        self.assertEqual(text.count("func.func"), 1)
        self.assertIn("arith.maximumf", text)
        self.assertIn("math.tanh", text)
        self.assertNotRegex(text, "stablehlo|chlo|mhlo|jax\\.")

    def test_ops_left_although_the_passes_succeed(self):
        with self.assertRaisesRegex(ValueError, r"^no lowering to linalg for stablehlo\.custom_call$"):
            lower("""
                func.func public @main(%x: tensor<6x8xf32>) -> tensor<6x8xf32> {
                  %0 = stablehlo.custom_call @a_library_function(%x) : (tensor<6x8xf32>) -> tensor<6x8xf32>
                  return %0 : tensor<6x8xf32>
                }""")

    def test_unsigned_integers(self):
        """DHIR takes signless types: the ops, not the types, say that the numbers are unsigned."""
        text = lower("""
            func.func public @main(%x: tensor<6xui32>, %y: tensor<6xui32>) -> tensor<6xui32> {
              %0 = stablehlo.divide %x, %y : tensor<6xui32>
              %1 = stablehlo.shift_right_logical %0, %y : tensor<6xui32>
              return %1 : tensor<6xui32>
            }""")
        self.assertRegex(text, r"@model\(%arg0: tensor<6xi32>, %arg1: tensor<6xi32>\) -> tensor<6xi32>")
        self.assertIn("arith.divui", text)
        self.assertIn("arith.shrui", text)
        self.assertNotIn("ui32", text.replace("divui", "").replace("shrui", ""))

    def test_more_than_one_function(self):
        with self.assertRaisesRegex(ValueError, "^2 functions are left after inlining, expected 1$"):
            lower("""
                func.func public @main(%x: tensor<6xf32>) -> tensor<6xf32> { return %x : tensor<6xf32> }
                func.func public @other(%x: tensor<6xf32>) -> tensor<6xf32> { return %x : tensor<6xf32> }""")


class Gelu(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.gelu(x)


class FromTorch(unittest.TestCase):
    def test_both_steps(self):
        program = export.exporting.export_program(Gelu(), (torch.rand(6, 8),))
        module = fx.export_and_import(program, output_type="torch", func_name="gelu", decomposition_table={})
        lowering.run_passes(module, export.TO_STABLEHLO)
        self.assertIn("stablehlo.", str(module))
        lowering.to_linalg(module, "gelu")
        text = str(module)
        self.assertRegex(text, r"func\.func @gelu\(%arg0: tensor<6x8xf32>\) -> tensor<6x8xf32> \{")
        self.assertIn("linalg.generic", text)
        self.assertNotRegex(text, r"stablehlo|chlo|torch\.")

    def test_torch_op_without_a_stablehlo_lowering(self):
        """The error names the op; that of fx.export_and_import would not."""
        lowering.import_stablehlo()
        with Context() as context:
            register_dialect(context)
            module = Module.parse("""
                func.func @f(%x: !torch.vtensor<[6,8],f32>) -> !torch.vtensor<[6,8],f32> {
                  %0 = torch.operator "test.unknown"(%x) : (!torch.vtensor<[6,8],f32>) -> !torch.vtensor<[6,8],f32>
                  return %0 : !torch.vtensor<[6,8],f32>
                }""")
            with self.assertRaises(Exception) as cm:
                lowering.run_passes(module, export.TO_STABLEHLO)
        reason = export.exporting.first_error(str(cm.exception))
        self.assertRegex(reason, r"^failed to legalize operation 'torch\.operator'")


if __name__ == "__main__":
    unittest.main()
