"""frontends/onnx/import_onnx.py's preparation of a model (shapes, opset, constant folding), and the inputs
frontends/onnxzoo/export.py makes, on small models built here."""
import argparse
import contextlib
import importlib.metadata
import importlib.util
import io
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "onnx" / "import_onnx.py"
sys.path[:0] = [str(REPO / "frontends" / "onnxzoo"), str(REPO / "frontends" / "onnx")]
import export  # noqa: E402
import import_onnx  # noqa: E402


TOKEN = np.arange(8.0).reshape(1, 1, 8)


def constant(name, data, dtype):
    return numpy_helper.from_array(np.array(data, dtype), name)


def values(shapes):
    """The graph's record of float values, from [(name, shape)]; a shape of None is one that the model does not give."""
    return [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in shapes]


def model(nodes, inputs, outputs, initializers=(), opset=20, ir_version=10, inside=(), domains=()):
    graph = helper.make_graph(nodes, "g", values(inputs), values(outputs), list(initializers),
                              value_info=values(inside))
    opsets = [helper.make_opsetid("", opset), *(helper.make_opsetid(d, 1) for d in domains)]
    return helper.make_model(graph, opset_imports=opsets, ir_version=ir_version)


def scaled(batch="N", opset=20, listed=False, inside=(), output=None):
    """y = relu(x * w) with x of shape [batch, 3]. With listed, the initializer w is also a graph input, as in files of
    IR version 3. inside is what the file says of the value m between the operators, output the shape it gives y."""
    return model([helper.make_node("Mul", ["x", "w"], ["m"]), helper.make_node("Relu", ["m"], ["y"])],
                 [("x", [batch, 3])] + ([("w", [3])] if listed else []), [("y", output or [batch, 3])],
                 [constant("w", [1, 2, 3], np.float32)], opset, 3 if listed else 10, inside)


def custom(inside=()):
    """y = relu(f(x)), where f is an operator of a domain that the shape inference does not know."""
    return model([helper.make_node("F", ["x"], ["m"], domain="other"), helper.make_node("Relu", ["m"], ["y"])],
                 [("x", ["N", 3])], [("y", ["N", 3])], inside=inside, domains=["other"])


def branches(domain=""):
    """y = if c: relu(x) else x * x, where the file has a shape for the first result, t, of another batch than x's.
    With a domain, the relu is that domain's, which the shape inference does not know, and the file has no shape for
    t."""
    def branch(op, inputs, inside, domain=""):
        nodes = [helper.make_node(op, inputs, ["t"], domain=domain), helper.make_node("Identity", ["t"], ["r"])]
        return helper.make_graph(nodes, op, [], values([("r", [1, 3])]), value_info=values(inside))

    known = [] if domain else [("t", [1, 3])]
    node = helper.make_node("If", ["c"], ["y"], then_branch=branch("Relu", ["x"], known, domain),
                            else_branch=branch("Mul", ["x", "x"], []))
    return model([node], [("x", ["N", 3])], [("y", ["N", 3])], [constant("c", True, np.bool_)],
                 domains=[domain] if domain else [])


def quiet(function, *args, **kwargs):
    """(the result of function, what it wrote to stderr)"""
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        return function(*args, **kwargs), err.getvalue()


def class_token(listed=False):
    """A token expanded by a shape that is computed from constants alone, and joined to x, as vision transformers have
    it: Where(Equal([1, -1, -1], ones * -1), ones, [1, -1, -1]) is [1, 1, 1]. With listed, the token is also a graph
    input."""
    nodes = [helper.make_node("ConstantOfShape", ["rank"], ["ones"], value=constant("v", [1], np.int64)),
             helper.make_node("Mul", ["ones", "minus"], ["minuses"]),
             helper.make_node("Equal", ["wanted", "minuses"], ["keep"]),
             helper.make_node("Where", ["keep", "ones", "wanted"], ["shape"]),
             helper.make_node("Expand", ["token", "shape"], ["expanded"]),
             helper.make_node("Concat", ["expanded", "x"], ["y"], axis=1)]
    return model(nodes, [("x", [1, 4, 8])] + ([("token", [1, 1, 8])] if listed else []), [("y", [1, 5, 8])],
                 [constant("rank", [3], np.int64), constant("minus", -1, np.int64),
                  constant("wanted", [1, -1, -1], np.int64), constant("token", TOKEN, np.float32)],
                 ir_version=3 if listed else 10)


def folded(size, op="Neg", **attributes):
    """The operators left of y = x + op(c), with c a constant of this shape, after the folding, and its warnings."""
    proto = model([helper.make_node(op, ["c"], ["d"], **attributes), helper.make_node("Add", ["x", "d"], ["y"])],
                  [("x", [1])], [("y", None)], [constant("c", np.ones(size), np.float32)])
    proto, err = quiet(import_onnx.prepare, proto, fold_constants=True)
    return [n.op_type for n in proto.graph.node], err


def shapes(proto):
    """{value name: shape} of everything whose type is known."""
    return {v.name: import_onnx.static_shape(v) for v in [*proto.graph.value_info, *proto.graph.output]}


class FixDims(unittest.TestCase):
    def test_the_shape_reaches_every_value(self):
        original = scaled()
        fixed = import_onnx.prepare(original, dims={"x": [6, 3]})
        self.assertEqual(shapes(fixed), {"m": [6, 3], "y": [6, 3]})
        self.assertEqual(import_onnx.static_shape(original.graph.input[0]), [None, 3])  # a copy was changed

    def test_shapes_that_the_file_has_for_another_batch(self):
        fixed, err = quiet(import_onnx.prepare, scaled(inside=[("m", [1, 3])], output=[1, 3]), dims={"x": [6, 3]})
        self.assertEqual((shapes(fixed), err), ({"m": [6, 3], "y": [6, 3]}, ""))
        # Only the file knows the shape of an unknown operator's result, which may be that of another batch.
        warning = "warning: 1 value(s) keep the shapes that the file gives, the first {}, from F: "
        fixed, err = quiet(import_onnx.prepare, custom(inside=[("m", [6, 3])]), dims={"x": [6, 3]})
        self.assertEqual(shapes(fixed), {"m": [6, 3], "y": [6, 3]})
        self.assertIn(warning.format("m"), err)
        last = model([helper.make_node("F", ["x"], ["y"], domain="other")], [("x", ["N", 3])], [("y", [6, 3])],
                     domains=["other"])
        fixed, err = quiet(import_onnx.prepare, last, dims={"x": [6, 3]})
        self.assertEqual(shapes(fixed), {"y": [6, 3]})
        self.assertIn(warning.format("y"), err)
        # Those inside the branches of an If too.
        fixed, err = quiet(import_onnx.prepare, branches(), dims={"x": [6, 3]})
        inner = {v.name: import_onnx.static_shape(v) for g in import_onnx.graphs(fixed.graph)
                 for v in [*g.value_info, *g.output]}
        self.assertEqual((inner, err), ({"t": [6, 3], "r": [6, 3], "y": [6, 3]}, ""))
        # Shapes that stay the same leave everything as it is.
        same = scaled(batch=1, inside=[("m", [1, 3])])
        self.assertEqual(import_onnx.fix_dims(same, {"x": [1, 3]}), same)

    def test_an_input_without_a_shape(self):
        proto = scaled()
        proto.graph.input[0].type.tensor_type.ClearField("shape")
        self.assertIsNone(import_onnx.static_shape(proto.graph.input[0]))
        self.assertEqual(shapes(import_onnx.prepare(proto, dims={"x": [6, 3]}))["y"], [6, 3])

    def test_before_the_upgrade_of_an_old_file(self):
        """The upgrade from opset 6 stops at a symbolic dimension."""
        with self.assertRaisesRegex(RuntimeError, "param instead of an int"), contextlib.redirect_stderr(io.StringIO()):
            import_onnx.prepare(scaled(opset=6, listed=True))
        fixed = import_onnx.prepare(scaled(opset=6, listed=True), dims={"x": [6, 3]})
        self.assertEqual(fixed.opset_import[0].version, import_onnx.DEFAULT_OPSET)
        self.assertEqual(shapes(fixed)["y"], [6, 3])

    def test_wrong_shapes(self):
        for dims, message in (({"y": [6, 3]}, "no input 'y'; its inputs: x$"), ({"w": [3]}, "no input 'w'"),
                              ({"x": [6, 4]}, r"has the shape \[\?, 3\], which cannot become \[6, 4\]"),
                              ({"x": [6]}, "which cannot become")):
            with self.subTest(dims=dims), self.assertRaisesRegex(ValueError, message):
                import_onnx.fix_dims(scaled(listed=True), dims)

    def test_command_line(self):
        self.assertEqual(import_onnx.input_dims("images:0=1,224"), ("images:0", [1, 224]))
        for bad in ("x", "=1", "x=", "x=0,3", "x=N,3", "x=-1"):
            with self.subTest(bad=bad), self.assertRaises(argparse.ArgumentTypeError):
                import_onnx.input_dims(bad)


class Warnings(unittest.TestCase):
    """What prepare() warns of, since the import would go on with it."""

    def test_none(self):
        self.assertEqual(quiet(import_onnx.prepare, scaled(), dims={"x": [6, 3]})[1], "")
        # A result that is left out has the name "", and a sequence has no shape.
        nodes = [helper.make_node("Dropout", ["x"], ["m", ""]),
                 helper.make_node("SequenceConstruct", ["m", "x"], ["s"]),
                 helper.make_node("ConcatFromSequence", ["s"], ["y"], axis=0)]
        self.assertEqual(quiet(import_onnx.prepare, model(nodes, [("x", [6, 3])], [("y", [12, 3])]))[1], "")

    def test_an_input_that_is_not_static(self):
        self.assertIn("warning: input x has the shape [?, 3]: --fix-dims x=D0,D1,... gives it one",
                      quiet(import_onnx.prepare, scaled())[1])

    def test_a_result_of_unknown_shape(self):
        """torch-mlir would take one that has a type but no shape for a scalar."""
        for inside in ([], [("m", None)]):
            with self.subTest(inside=inside):
                err = quiet(import_onnx.prepare, custom(inside), dims={"x": [6, 3]})[1]
                self.assertIn("warning: no shape could be inferred for 1 value(s), the first m, from F", err)
        err = quiet(import_onnx.prepare, branches("other"), dims={"x": [6, 3]})[1]
        self.assertIn("for 1 value(s), the first t, from Relu", err)

    def test_dimensions_known_at_run_time(self):
        proto = model([helper.make_node("NonZero", ["x"], ["i"]), helper.make_node("Cast", ["i"], ["y"], to=1)],
                      [("x", [6, 3])], [("y", [2, None])])
        self.assertIn("warning: 2 value(s) have dimensions that are only known at run time, the first i, from NonZero; "
                      "--fold-constants may compute them", quiet(import_onnx.prepare, proto)[1])
        self.assertNotIn("at run time", quiet(import_onnx.prepare, scaled())[1])  # x itself is not static

    def test_shapes_that_contradict_each_other(self):
        product = model([helper.make_node("MatMul", ["x", "w"], ["y"])], [("x", ["N", None])], [("y", ["N", 4])],
                        [constant("w", np.zeros((10, 4)), np.float32)])
        for proto, dims in ((product, {"x": [6, 8]}), (scaled(batch=6, output=[1, 3]), None)):
            with self.subTest(dims=dims):
                err = quiet(import_onnx.prepare, proto, dims=dims)[1]
                self.assertIn("warning: the shapes do not go together: ", err)
                self.assertNotIn("--fold-constants", err)  # it would not help

    def test_a_model_above_the_opset(self):
        proto, err = quiet(import_onnx.prepare, scaled(batch=1, opset=20), opset=19)
        self.assertEqual(proto.opset_import[0].version, 20)
        self.assertIn("warning: the model uses opset 20, above 19; importing it at 20", err)


class Functions(unittest.TestCase):
    def test_the_functions_of_a_file_are_inlined(self):
        """The upgrade would drop them, and torch-mlir's importer does not know them."""
        body = [helper.make_node("Relu", ["a"], ["b"])]
        function = helper.make_function("other", "F", ["a"], ["b"], body, [helper.make_opsetid("", 18)])
        proto = custom()
        proto.functions.append(function)
        proto.opset_import[0].version = 18
        proto, err = quiet(import_onnx.prepare, proto, dims={"x": [6, 3]})
        self.assertEqual(([n.op_type for n in proto.graph.node], err), (["Relu", "Relu"], ""))
        self.assertEqual(proto.opset_import[0].version, import_onnx.DEFAULT_OPSET)


class FoldConstants(unittest.TestCase):
    def test_off_by_default(self):
        proto, err = quiet(import_onnx.prepare, class_token())
        self.assertIn("only known at run time, the first expanded, from Expand; --fold-constants may compute them", err)
        ops = [n.op_type for n in proto.graph.node]
        self.assertEqual(ops, ["ConstantOfShape", "Mul", "Equal", "Where", "Expand", "Concat"])

    def test_nothing_changes_without_options(self):
        """A model at the opset of the import only gets the shapes that can be inferred."""
        for original in (scaled(batch=1, inside=[("m", [1, 3])]), class_token()):
            proto, _ = quiet(import_onnx.prepare, original)
            self.assertEqual(proto, onnx.shape_inference.infer_shapes(original, data_prop=True))

    def test_a_computed_shape_becomes_a_constant(self):
        for listed in (False, True):  # an initializer that is also a graph input is a constant too
            with self.subTest(listed=listed):
                original = class_token(listed)
                proto, err = quiet(import_onnx.prepare, original, fold_constants=True)
                self.assertEqual(([n.op_type for n in proto.graph.node], err), (["Concat"], ""))
                known = {i.name: numpy_helper.to_array(i) for i in proto.graph.initializer}
                np.testing.assert_array_equal(known[proto.graph.node[0].input[0]], TOKEN)
                self.assertEqual([v.name for v in original.graph.input], ["x", "token"] if listed else ["x"])
                onnx.checker.check_model(proto)  # up to IR version 3, every initializer must be a graph input

    def test_after_the_shapes_are_fixed(self):
        """What depends on the shape of an input is a constant once that is fixed."""
        nodes = [helper.make_node("Shape", ["x"], ["shape"]), helper.make_node("Expand", ["one", "shape"], ["ones"]),
                 helper.make_node("Add", ["x", "ones"], ["y"])]
        proto = model(nodes, [("x", ["N", 3])], [("y", ["N", 3])], [constant("one", 1, np.float32)])
        proto, err = quiet(import_onnx.prepare, proto, dims={"x": [6, 3]}, fold_constants=True)
        self.assertEqual(([n.op_type for n in proto.graph.node], shapes(proto)["y"], err), (["Add"], [6, 3], ""))

    def test_quantization_stays(self):
        nodes = [helper.make_node("DequantizeLinear", ["w", "scale"], ["d"]),
                 helper.make_node("Mul", ["x", "d"], ["y"])]
        proto = model(nodes, [("x", [6, 3])], [("y", [6, 3])],
                      [constant("w", [1, 2, 3], np.int8), constant("scale", 0.5, np.float32)])
        proto, err = quiet(import_onnx.prepare, proto, fold_constants=True)
        self.assertEqual(([n.op_type for n in proto.graph.node], err), (["DequantizeLinear", "Mul"], ""))

    def test_limits(self):
        self.assertEqual(folded([8192]), (["Add"], ""))
        ops, err = folded([8193])
        self.assertEqual(ops, ["Neg", "Add"])
        self.assertIn("warning: --fold-constants left operators whose inputs are all constants: Neg;", err)
        self.assertEqual(folded([8193, 2], "Transpose"), (["Add"], ""))

    def test_operators_left_inside_others(self):
        """One in the body of a Loop is named, but not the Loop, which has only constant inputs but also uses x."""
        body = helper.make_graph(
            [helper.make_node("Identity", ["go"], ["on"]), helper.make_node("Neg", ["big"], ["t"]),
             helper.make_node("Add", ["x", "t"], ["r"])], "body",
            [helper.make_tensor_value_info("i", TensorProto.INT64, []),
             helper.make_tensor_value_info("go", TensorProto.BOOL, [])],
            [helper.make_tensor_value_info("on", TensorProto.BOOL, []), *values([("r", [8193])])])
        proto = model([helper.make_node("Loop", ["times", ""], ["y"], body=body)], [("x", [8193])], [("y", [2, 8193])],
                      [constant("big", np.ones(8193), np.float32), constant("times", 2, np.int64)])
        self.assertIn("inputs are all constants: Neg;", quiet(import_onnx.fold, proto)[1])

    def test_its_packages_make_an_export_out_of_date(self):
        """onnxscript folds with another package, whose version is also part of the onnx frontend's cache key."""
        from onnxscript import ir

        spec = importlib.util.spec_from_file_location("onnx_export", REPO / "frontends" / "onnx" / "export.py")
        onnx_export = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(onnx_export)
        packages = importlib.metadata.packages_distributions()[ir.Model.__module__.partition(".")[0]]
        self.assertLessEqual({"onnxscript", *packages}, set(onnx_export.PACKAGES))


class CommandLine(unittest.TestCase):
    """Through torch-mlir."""

    def run_script(self, proto, *args, **save):
        """(the process, the module or None)"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            onnx.save(proto, tmp / "m.onnx", **save)
            self.assertEqual((tmp / "m.weights").is_file(), bool(save))
            r = subprocess.run([sys.executable, SCRIPT, tmp / "m.onnx", "--name", "f", "-o", tmp / "f.mlir", *args],
                               capture_output=True, text=True, timeout=300)
            return r, (tmp / "f.mlir").read_text() if r.returncode == 0 else None

    def test_shapes_and_external_data(self):
        """The entry function has the shape given, and external data is read beside the model."""
        r, text = self.run_script(scaled(), "--fix-dims", "x=6,3", save_as_external_data=True, location="m.weights",
                                  size_threshold=0)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(text, r"func\.func @f\(%\w+: tensor<6x3xf32>\) -> tensor<6x3xf32>")
        self.assertRegex(text, r"dense<\[1\.0+e\+00, 2\.0+e\+00, 3\.0+e\+00\]>")
        self.assertNotIn("?", text)

    def test_folding(self):
        """Without the folding, the class token's shape is only known at run time."""
        for args, dynamic in ((), True), (("--fold-constants",), False):
            with self.subTest(args=args):
                r, text = self.run_script(class_token(), *args)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual("cf.assert" in text, dynamic)

    def test_a_shape_given_twice(self):
        r, _ = self.run_script(scaled(), "--fix-dims", "x=6,3", "--fix-dims", "x=5,3")
        self.assertEqual(r.returncode, 2)
        self.assertIn("error: --fix-dims gives the shape of one input more than once", r.stderr)


class Inputs(unittest.TestCase):
    """The inputs of frontends/onnxzoo/export.py."""

    def test_shapes(self):
        x = import_onnx.graph_inputs(scaled(listed=True))
        self.assertEqual([v.name for v in x], ["x"])
        self.assertEqual(export.input_shapes(x, {"x": {"shape": [6, 3]}}), {"x": [6, 3]})
        self.assertEqual(export.input_shapes(import_onnx.graph_inputs(scaled(batch=1)), {}), {"x": [1, 3]})
        with self.assertRaisesRegex(ValueError, r"input x has the shape \[\?, 3\] in the file: models.toml must"):
            export.input_shapes(x, {})
        x[0].type.tensor_type.ClearField("shape")
        with self.assertRaisesRegex(ValueError, "input x has no shape in the file: models.toml must"):
            export.input_shapes(x, {})
        self.assertEqual(export.input_shapes(x, {"x": {"shape": [6, 3]}}), {"x": [6, 3]})
        self.assertEqual(export.input_shapes(x, {"x": {"shape": []}}), {"x": []})  # a scalar
        sequence = helper.make_tensor_sequence_value_info("s", TensorProto.FLOAT, None)
        with self.assertRaisesRegex(ValueError, "input s is not a tensor"):
            export.input_shapes([sequence], {})
        with self.assertRaisesRegex(ValueError, "no input w; its inputs: x"):
            export.input_shapes(x, {"w": {}})

    def test_values(self):
        def make(dtype, /, **spec):
            return export.random_input(np.random.default_rng(0), "x", [50, 40], np.dtype(dtype), spec)

        x = make("float32", low=-2, high=3)
        self.assertEqual((x.dtype, x.shape), (np.float32, (50, 40)))
        self.assertTrue(-2 <= x.min() < -1.9 and 2.9 < x.max() <= 3)
        np.testing.assert_array_equal(x, make("float32", low=-2, high=3))
        ids = make("int64", low=0, high=3)
        self.assertEqual((ids.dtype, set(ids.flat)), (np.int64, {0, 1, 2, 3}))
        self.assertEqual(make("uint8", low=0, high=255).max(), 255)
        for dtype, spec, message in (("int64", {}, "must give low and high"),
                                     ("bool", {"low": 0, "high": 1}, "only floats and integers"),
                                     ("float32", {"dtype": "int64"}, "not int64 as in models.toml")):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, message):
                make(dtype, **spec)

    def test_all_of_a_model(self):
        """The same seed gives the same inputs, those that the export keeps."""
        entry = [{"name": "x", "shape": [6, 3], "low": 5, "high": 6}]
        feeds = export.random_inputs(scaled(listed=True), entry, 0)
        self.assertEqual({k: (v.shape, v.dtype) for k, v in feeds.items()}, {"x": ((6, 3), np.float32)})
        self.assertTrue((5 <= feeds["x"]).all())
        np.testing.assert_array_equal(feeds["x"], export.random_inputs(scaled(listed=True), entry, 0)["x"])


class Outputs(unittest.TestCase):
    def test_shapes(self):
        """The module must return what ONNX Runtime computed: a file can declare an output of another batch."""
        module = "module {\n  func.func @f(%arg0: tensor<6x3xf32>) -> (tensor<6x3xf32>, tensor<6xi64>) {\n"
        x, y = np.zeros((6, 3), np.float32), np.zeros(6, np.int64)
        export.check_shapes(module, [x, y])
        for outputs, message in (([x[:1], y], r"shapes \[\[6, 3\], \[6\]\], ONNX Runtime \[\[1, 3\], \[6\]\]"),
                                 ([x], "returns the shapes"), ([x, [y]], "output 1 is a list: only tensors")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                export.check_shapes(module, outputs)

    def test_the_exporter_compares_them(self):
        """Nothing is written for a module that returns [3, 6] where ONNX Runtime has [6, 3]."""
        entry = types.SimpleNamespace(name="f", url="", sha256="", inputs=None)
        result = np.arange(18, dtype=np.float32).reshape(6, 3)

        def run(shape):
            module = f"func.func @f(%arg0: tensor<6x3xf32>) -> tensor<{shape}xf32> {{\n"
            with tempfile.TemporaryDirectory() as tmp:
                tmp = pathlib.Path(tmp)
                onnx.save(scaled(batch=6), tmp / "f.onnx")
                with mock.patch.object(export.manifest, "load", lambda: {"onnxzoo": [entry]}), \
                        mock.patch.object(export, "fetch", lambda *_: tmp / "f.onnx"), \
                        mock.patch.object(export, "run_onnxruntime", lambda *_: ([result], "ORT_ENABLE_ALL")), \
                        mock.patch.object(export, "version", lambda _: "0"), \
                        mock.patch.object(import_onnx, "import_onnx", lambda *_: module), \
                        mock.patch.object(sys, "argv", ["export.py", "--model", "f", "--out", str(tmp / "out")]):
                    export.main()
                return (tmp / "out" / "f.cache_key").is_file()

        self.assertTrue(run("6x3"))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            run("3x6")
        self.assertIn("error: ValueError: the imported module returns the shapes [[3, 6]], ONNX Runtime [[6, 3]]",
                      err.getvalue())


if __name__ == "__main__":
    unittest.main()
