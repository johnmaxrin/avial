"""frontends/common/emit_driver.py: the signature parser, the C types and tolerances, and the driver it writes."""
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "frontends" / "common" / "emit_driver.py"
sys.path.insert(0, str(SCRIPT.parent))
import emit_driver  # noqa: E402


def texts(types):
    return [t.text for t in types]


def signature(line):
    """parse_signature on a func.func line, from its argument list, as read_signature calls it."""
    inputs, results = emit_driver.parse_signature(line, line.index("("))
    return texts(inputs), texts(results)


class TensorTypes(unittest.TestCase):
    def test_shape_and_c_type(self):
        t = emit_driver.TensorType("4x3xf32")
        self.assertEqual((t.shape, t.elem, t.ctype, t.kind, t.numel), ([4, 3], "f32", "float", "float", 12))
        self.assertEqual(t.strides(), [3, 1])

    def test_every_element_type(self):
        expected = {"f32": ("float", "float"), "f64": ("double", "float"), "i64": ("int64_t", "int"),
                    "i32": ("int32_t", "int"), "i16": ("int16_t", "int"), "i8": ("int8_t", "int"),
                    "i1": ("uint8_t", "int")}
        for elem, (ctype, kind) in expected.items():
            with self.subTest(elem=elem):
                t = emit_driver.TensorType(f"2x{elem}")
                self.assertEqual((t.ctype, t.kind), (ctype, kind))

    def test_zero_d(self):
        t = emit_driver.TensorType("f64")
        self.assertEqual((t.shape, t.numel, t.strides()), ([], 1, []))
        self.assertEqual(t.params(), ["double *", "double *", "int64_t"])
        self.assertEqual(t.args("y"), ["y", "y", "0"])

    def test_memref_descriptor(self):
        t = emit_driver.TensorType("2x3x4xi32")
        self.assertEqual(t.params(), ["int32_t *", "int32_t *", "int64_t"] + ["int64_t"] * 6)
        self.assertEqual(t.args("in0"), ["in0", "in0", "0", "2", "3", "4", "12", "4", "1"])

    def test_empty_dimension(self):
        self.assertEqual(emit_driver.TensorType("2x0xi1").numel, 0)

    def test_unsupported_types(self):
        for text, message in (("4x?xf32", "dynamic dimension"), ("4xbf16", "element type bf16 is not supported"),
                              ("4xindex", "element type index is not supported"),
                              ("4xf32, #enc", "has an encoding")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                emit_driver.TensorType(text)


class Splitting(unittest.TestCase):
    def test_split_top_level(self):
        self.assertEqual(emit_driver.split_top_level("(a, (b), <c>) -> x"), ("a, (b), <c>", " -> x"))
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            emit_driver.split_top_level("(a, (b)")

    def test_split_list(self):
        self.assertEqual(emit_driver.split_list("a, b<1, 2>, {c, d} ,, "), ["a", "b<1, 2>", "{c, d}"])
        self.assertEqual(emit_driver.split_list(""), [])

    def test_first_type(self):
        self.assertEqual(emit_driver.first_type("tensor<2x3xf32> {foo = 1} loc(#l)"), "tensor<2x3xf32>")
        self.assertEqual(emit_driver.first_type("tensor<2xf32>"), "tensor<2xf32>")
        self.assertEqual(emit_driver.first_type("tensor<2xf32>{"), "tensor<2xf32>")

    def test_arrows_and_comparisons_are_not_brackets(self):
        attr = "{m = affine_map<(d0) -> (d0)>, s = affine_set<(d0) : (d0 >= 0)>}"
        self.assertEqual(emit_driver.split_top_level(f"({attr}, x) -> y"), (f"{attr}, x", " -> y"))
        self.assertEqual(emit_driver.split_list(f"a {attr}, b"), [f"a {attr}", "b"])
        self.assertEqual(emit_driver.first_type("tuple<() -> f32, i1> {x}"), "tuple<() -> f32, i1>")

    def test_strings_are_skipped(self):
        for string in ('"a) b"', '"a, b"', r'"a \") b"', '"<"', '"}>])"', r'"\\"'):
            with self.subTest(string=string):
                self.assertEqual(emit_driver.split_top_level(f"(a {{n = {string}}}, b) c"),
                                 (f"a {{n = {string}}}, b", " c"))
                self.assertEqual(emit_driver.split_list(f"a {string}, b"), [f"a {string}", "b"])
                self.assertEqual(emit_driver.first_type(f"t<{string}> x"), f"t<{string}>")


class ParseSignature(unittest.TestCase):
    def test_inputs_then_results(self):
        self.assertEqual(
            signature("func.func @f(%a: tensor<2x3xf32> {torch.x = 1}, %b: tensor<i64>) -> "
                      "(tensor<2xf32>, tensor<2xi1>) {"),
            (["2x3xf32", "i64"], ["2xf32", "2xi1"]))

    def test_one_result_without_parentheses(self):
        self.assertEqual(signature("func.func @f(%a: tensor<2xf32>) -> tensor<2xf32> attributes {x} {"),
                         (["2xf32"], ["2xf32"]))

    def test_locations_and_result_attributes(self):
        self.assertEqual(signature("func.func @f(%a: tensor<2xf32> loc(#loc1)) -> (tensor<2xf32> {r.x}) {"),
                         (["2xf32"], ["2xf32"]))

    def test_attributes_with_brackets_in_strings_and_arrows(self):
        self.assertEqual(signature('func.func @f(%x: tensor<2xf32> {my.note = "a) b"}, %y: tensor<3xf32>) -> '
                                   'tensor<4xf32> {'), (["2xf32", "3xf32"], ["4xf32"]))
        self.assertEqual(signature('func.func @f(%x: tensor<2xf32> {my.note = "x)"}) -> '
                                   '(tensor<2xf32> {r.note = "->, ("}, tensor<2xi64>) {'),
                         (["2xf32"], ["2xf32", "2xi64"]))
        self.assertEqual(signature("func.func @f(%x: tensor<2xf32> {x = affine_map<(d0) -> (d0)>}, "
                                   "%y: tensor<3xf32>) -> tensor<4xf32> {"), (["2xf32", "3xf32"], ["4xf32"]))

    def test_no_inputs_or_no_results(self):
        self.assertEqual(signature("func.func @f() -> tensor<2xf32> {"), ([], ["2xf32"]))
        self.assertEqual(signature("func.func @f(%a: tensor<2xf32>) {"), (["2xf32"], []))

    def test_memrefs_are_rejected(self):
        for line in ("func.func @f(%a: memref<2xf32>) {", "func.func @f(%a: tensor<2xf32>) -> memref<2xf32> {"):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "before bufferization"):
                signature(line)

    def test_scalars_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "f32 is not a tensor"):
            signature("func.func @f(%a: f32) -> tensor<2xf32> {")


class ReadSignature(unittest.TestCase):
    MODULE = """module {
  // func.func @commented(%a: tensor<2xf32>) -> tensor<2xf32>
  func.func private @helper(%a: tensor<2xf32>) -> tensor<2xf32>
  func.func @main(%a: tensor<2xf32>, %b: tensor<2x2xi64>) -> tensor<2xf32> {
    return %a : tensor<2xf32>
  }
  func.func public @"quoted"(%a: tensor<3xi32>) -> tensor<3xi32> {
    return %a : tensor<3xi32>
  }
  func.func @"my-model"(%a: tensor<3xi32>) -> tensor<3xi32> {
    return %a : tensor<3xi32>
  }
}
"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.mlir = self.dir / "m.mlir"
        self.mlir.write_text(self.MODULE)

    def tearDown(self):
        self.tmp.cleanup()

    def test_named_function(self):
        name, inputs, results = emit_driver.read_signature(self.mlir, "main")
        self.assertEqual((name, texts(inputs), texts(results)), ("main", ["2xf32", "2x2xi64"], ["2xf32"]))

    def test_quoted_name(self):
        self.assertEqual(emit_driver.read_signature(self.mlir, "quoted")[0], "quoted")

    def test_several_functions_need_a_name(self):
        with self.assertRaisesRegex(ValueError, "several functions in the module; pass --function"):
            emit_driver.read_signature(self.mlir, None)

    def test_the_only_public_function(self):
        one = self.dir / "one.mlir"
        one.write_text("func.func private @h(%x: tensor<4xf64>) -> tensor<4xf64>\n"
                       "func.func @only(%x: tensor<4xf64>) -> tensor<4xf64> {\n}\n")
        self.assertEqual(emit_driver.read_signature(one, None)[0], "only")

    def read(self, text, function=None):
        path = self.dir / "text.mlir"
        path.write_text(text)
        name, inputs, results = emit_driver.read_signature(path, function)
        return name, texts(inputs), texts(results)

    def test_signature_over_several_lines(self):
        expected = ("f", ["2xf32", "3xf32"], ["4xf32", "5xi64"])
        for text in ("func.func @f(%x: tensor<2xf32>,\n %y: tensor<3xf32>) -> (tensor<4xf32>, tensor<5xi64>) {\n}\n",
                     "func.func @f(%x: tensor<2xf32>, %y: tensor<3xf32>)\n -> (tensor<4xf32>, tensor<5xi64>) {\n}\n",
                     "func.func @f(%x: tensor<2xf32>, %y: tensor<3xf32>) ->\n (tensor<4xf32>,\n tensor<5xi64>)\n{\n}\n",
                     "func.func public\n@f\n(\n%x: tensor<2xf32>, %y: tensor<3xf32>\n) -> (tensor<4xf32>, tensor<5xi64>)"
                     "\nattributes {a} {\n}\n",
                     "func.func @f(%x: tensor<2xf32>,  // the first, a \"(\"\n  // and\n  %y: tensor<3xf32> {n = \"//\"})"
                     " -> (tensor<4xf32>, tensor<5xi64>) {\n}\n"):
            with self.subTest(text=text):
                self.assertEqual(self.read(text), expected)

    def test_functions_after_one_over_several_lines(self):
        text = ("func.func @f(%x: tensor<2xf32>)\n    -> tensor<2xf32> {\n  return %x : tensor<2xf32>\n}\n"
                "func.func private @h(%x: tensor<9xf32>)\n    -> tensor<9xf32>\n"
                "func.func @g(%x: tensor<3xf32>) -> tensor<3xf32> {\n}\n")
        self.assertEqual(self.read(text, "f"), ("f", ["2xf32"], ["2xf32"]))
        self.assertEqual(self.read(text, "g"), ("g", ["3xf32"], ["3xf32"]))
        with self.assertRaisesRegex(ValueError, "no @h found"):
            self.read(text, "h")

    def test_signature_cut_short(self):
        with self.assertRaisesRegex(ValueError, "unbalanced function signature"):
            self.read("func.func @f(%x: tensor<2xf32>,\n")

    def test_a_function_named_in_a_string_is_not_one(self):
        self.assertEqual(self.read('module attributes {n = "func.func @s("} {\n'
                                   "func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n}\n}\n")[0], "f")

    def test_private_commented_and_missing_functions_are_not_found(self):
        for function in ("helper", "commented", "nope"):
            with self.subTest(function=function), self.assertRaisesRegex(ValueError, f"no @{function} found"):
                emit_driver.read_signature(self.mlir, function)
        empty = self.dir / "empty.mlir"
        empty.write_text("module {}\n")
        with self.assertRaisesRegex(ValueError, "no public func.func found"):
            emit_driver.read_signature(empty, None)

    def test_name_must_be_a_c_identifier(self):
        with self.assertRaisesRegex(ValueError, "is not a C identifier"):
            emit_driver.read_signature(self.mlir, "my-model")


class DeclaredTolerances(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mlir = pathlib.Path(self.tmp.name) / "m.mlir"
        self.json = self.mlir.with_suffix(".json")

    def tearDown(self):
        self.tmp.cleanup()

    def declare(self, meta):
        self.json.write_text(json.dumps(meta))
        return emit_driver.declared_tolerances(self.mlir)

    def test_defaults_without_a_json_file(self):
        self.assertEqual(emit_driver.declared_tolerances(self.mlir), (emit_driver.RTOL, emit_driver.ATOL))
        self.assertEqual((emit_driver.RTOL, emit_driver.ATOL), (1e-4, 1e-4))

    def test_declared_values(self):
        self.assertEqual(self.declare({"function": "m"}), (1e-4, 1e-4))
        self.assertEqual(self.declare({"rtol": 0.01}), (0.01, 1e-4))
        self.assertEqual(self.declare({"rtol": 0, "atol": 1}), (0, 1))

    def test_bad_values(self):
        for meta, message in (([1], "expected a JSON object"), ({"rtol": "x"}, "rtol is 'x', not a number"),
                              ({"atol": True}, "atol is True, not a number"),
                              ({"atol": None}, "atol is None, not a number")):
            with self.subTest(meta=meta), self.assertRaisesRegex(ValueError, message):
                self.declare(meta)

    def test_not_json(self):
        self.json.write_text("{bad")
        with self.assertRaises(ValueError):
            emit_driver.declared_tolerances(self.mlir)


class CLiteral(unittest.TestCase):
    def test_float(self):
        for x, literal in ((0, "0.0f"), (1, "1.0f"), (1e-5, "1e-05f"), (1e-4, "0.0001f"), (0.5, "0.5f")):
            with self.subTest(x=x):
                self.assertEqual(emit_driver.c_literal(x, "float"), literal)

    def test_double(self):
        self.assertEqual(emit_driver.c_literal(2, "double"), "2.0")
        self.assertEqual(emit_driver.c_literal(1e-5, "double"), "1e-05")


class Emit(unittest.TestCase):
    T = emit_driver.TensorType

    def test_compare_per_element_type(self):
        src = emit_driver.emit("m", [self.T("4xf32")], [self.T("4xf32"), self.T("2xf64"), self.T("3xi64")], "root",
                               1e-4, 0)
        self.assertIn("void m(float *, float *, int64_t, int64_t, int64_t, float *, float *, int64_t, int64_t, "
                      "int64_t, double *, double *, int64_t, int64_t, int64_t, int64_t *, int64_t *, int64_t, "
                      "int64_t, int64_t);", src)
        self.assertIn("m(in0, in0, 0, 4, 1, out0, out0, 0, 4, 1, out1, out1, 0, 2, 1, out2, out2, 0, 3, 1);", src)
        self.assertIn('float *in0 = (float *)dh_read_raw(argv[1], ".in0.bin", sizeof(float), 4);', src)
        self.assertIn('int64_t *want2 = (int64_t *)dh_read_raw(argv[1], ".expected2.bin", sizeof(int64_t), 3);', src)
        self.assertIn("bad += dh_compare(out0, want0, 4, 0.0001f, 0.0f);", src)
        self.assertIn("bad += dh_compare_f64(out1, want1, 2, 0.0001, 0.0);", src)
        self.assertIn("bad += dh_compare_exact(out2, want2, sizeof(int64_t), 3);", src)
        self.assertIn("if (dh_is_result_root(rank)) {", src)
        self.assertIn("return dh_finish(rank, bad);", src)
        self.assertNotIn("MPI_Wtime", src)

    def test_compare_on_every_rank(self):
        src = emit_driver.emit("m", [], [self.T("2xf32")], "all", 0, 0)
        self.assertIn("if (1) {", src)
        self.assertNotIn("dh_is_result_root", src)

    def test_bench(self):
        src = emit_driver.emit("m", [self.T("2xf32")], [self.T("2xf32")], "root", 1e-4, 1e-4, bench=5, warmup=2)
        self.assertIn("double first_ms = (MPI_Wtime() - first_start) * 1e3;", src)
        self.assertIn("for (int w = 0; w < 2; w++)", src)
        self.assertIn("for (int it = 0; it < 5; it++) {", src)
        self.assertIn("dh_bench_end(rank, &bench);", src)
        self.assertNotIn("for (int w", emit_driver.emit("m", [], [self.T("2xf32")], "root", 0, 0, bench=1))

    def test_bench_checks_a_last_call(self):
        src = emit_driver.emit("m", [], [self.T("2xf32"), self.T("3xi32")], "root", 0, 0, bench=1)
        first, last = src.split("  dh_bench_end(rank, &bench);\n")
        compares = [line for line in first.splitlines() if "bad += " in line]
        self.assertEqual(len(compares), 2)
        lines = last.splitlines()
        # The first call's results must not pass for the last one's.
        self.assertEqual(lines[:2], ["  memset(out0, 0xff, sizeof(float) * 2);",
                                     "  memset(out1, 0xff, sizeof(int32_t) * 3);"])
        self.assertTrue(lines[2].startswith("  m("))
        self.assertEqual(lines[3:7], ["  if (dh_is_result_root(rank)) {", "    int first_bad = bad;", *compares])
        # A mismatch says which call it is from.
        self.assertEqual(lines[7:10], ["    if (bad != first_bad)",
                                       '      printf("the mismatches above are of the call after the timed ones\\n");',
                                       "  }"])


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.mlir = self.dir / "m.mlir"
        self.mlir.write_text("func.func @m(%a: tensor<2x3xf32>) -> tensor<2xf32> {\n}\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                              timeout=60)

    def test_writes_the_driver(self):
        r = self.run_script(self.mlir, "-o", self.dir / "d.c")
        self.assertEqual(r.returncode, 0, r.stderr)
        src = (self.dir / "d.c").read_text()
        self.assertTrue(src.startswith("// Generated by frontends/common/emit_driver.py for @m. Do not edit."))
        self.assertIn("dh_compare(out0, want0, 2, 0.0001f, 0.0001f);", src)

    def test_replaces_the_file_whole(self):
        """Another run may be compiling the previous one."""
        driver = self.dir / "d.c"
        driver.write_text("previous")
        with driver.open() as f:
            self.assertEqual(self.run_script(self.mlir, "-o", driver).returncode, 0)
            self.assertEqual(f.read(), "previous")
        self.assertIn("for @m", driver.read_text())
        self.assertEqual({p.name for p in self.dir.iterdir()}, {"d.c", "m.mlir"})
        self.assertIn("for @m", self.run_script(self.mlir, "-o", "/dev/stdout").stdout)

    def test_flags_override_the_declared_tolerances(self):
        self.mlir.with_suffix(".json").write_text('{"rtol": 0.5, "atol": 2}')
        self.assertIn("dh_compare(out0, want0, 2, 0.5f, 2.0f);", self.run_script(self.mlir).stdout)
        self.assertIn("dh_compare(out0, want0, 2, 0.0f, 2.0f);", self.run_script(self.mlir, "--rtol", 0).stdout)

    def test_errors(self):
        none = self.dir / "none.mlir"
        none.write_text("func.func @n(%a: tensor<2xf32>) {\n}\n")
        for args, message in (
                (["--bench", 0], "--bench 0 is not a positive number of calls"),
                (["--warmup", 2], "--warmup needs --bench"),
                (["--bench", 1, "--warmup", -1], "--warmup -1 is negative"),
                (["--atol", "nan"], "--atol nan is not a finite, non-negative number"),
                (["--rtol", -1], "--rtol -1.0 is not a finite, non-negative number"),
                (["--function", "x"], "no @x found")):
            with self.subTest(args=args):
                r = self.run_script(self.mlir, *args)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(message, r.stderr)
        r = self.run_script(none)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("@n returns nothing to check", r.stderr)

    def test_bad_json_names_the_file(self):
        self.mlir.with_suffix(".json").write_text('{"atol": "x"}')
        r = self.run_script(self.mlir)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("m.json: atol is 'x', not a number", r.stderr)


if __name__ == "__main__":
    unittest.main()
