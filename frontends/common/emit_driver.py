#!/usr/bin/env python3
"""Generate the MPI C driver that runs a model's entry function and checks it.

  emit_driver.py MODEL.mlir [--function NAME] -o driver.c

MODEL.mlir is the tensor-level module a frontend writes. Its entry function's
signature gives the calling convention after bufferization as the tests do it
(`dhir-opt --dhir-bufferize`): every input and then every result is passed as
a memref descriptor (allocated and aligned pointers, offset, sizes, strides),
results as trailing out-params.

The driver takes a data prefix P (`prog P`), reads input i from P.in<i>.bin,
calls the function, and compares result j with P.expected<j>.bin on the rank
hosting logical node zero (--compare-on root) or on every rank. It prints
each result's largest absolute difference and exits non-zero on a mismatch.
Only static shapes are supported. The tolerances are --rtol and --atol, else those
the exporter wrote to MODEL.json, else 1e-4.

With --bench ITERS [--warmup W] the driver also times the model: the first
call (checked as above) is timed on its own, since it includes one-time setup;
then W more calls warm up; then every rank meets at a barrier, the profiler's
counters are reset (if libdhir_profile is linked, see tests/tools/driver_utils.h)
and ITERS calls are timed. Rank 0 prints the profile, then one DHIR_BENCH line
per rank (first call, per-call mean/min/max in ms) and DHIR_BENCH_MAX (the
largest of each over the ranks). A last call, not timed, is checked as the first
was: data that stays on a GPU between calls must not be out of date.
"""
import argparse
import json
import math
import os
import pathlib
import re
import sys

# Default tolerances of the float comparison: |got - want| <= ATOL + RTOL * |want|.
# The exporters check their golden outputs against these too (artifacts.check_golden).
RTOL = 1e-4
ATOL = 1e-4

# MLIR element type -> (C type, kind). i1 is stored one byte per element.
ELEMENT_TYPES = {
    "f32": ("float", "float"),
    "f64": ("double", "float"),
    "i64": ("int64_t", "int"),
    "i32": ("int32_t", "int"),
    "i16": ("int16_t", "int"),
    "i8": ("int8_t", "int"),
    "i1": ("uint8_t", "int"),
}


class TensorType:
    # dims, each followed by 'x', then the element type: "4x?x3xf32" -> "4x?x3x", "f32"
    SHAPE = re.compile(r"((?:(?:\d+|\?)x)*)(.+)")

    def __init__(self, text):
        self.text = text
        if "," in text:
            raise ValueError(f"tensor<{text}> has an encoding; only plain tensors are supported")
        dims, self.elem = self.SHAPE.fullmatch(text).groups()
        dims = dims.split("x")[:-1]
        if "?" in dims:
            raise ValueError(f"tensor<{text}> has a dynamic dimension; "
                             "only static shapes are supported")
        if self.elem not in ELEMENT_TYPES:
            raise ValueError(f"tensor<{text}>: element type {self.elem} is not supported "
                             f"(supported: {', '.join(ELEMENT_TYPES)})")
        self.shape = [int(d) for d in dims]
        self.ctype, self.kind = ELEMENT_TYPES[self.elem]

    @property
    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def strides(self):
        strides, acc = [], 1
        for d in reversed(self.shape):
            strides.insert(0, acc)
            acc *= d
        return strides

    def params(self):
        """C parameter types of this memref's descriptor."""
        return [f"{self.ctype} *", f"{self.ctype} *", "int64_t"] + \
            ["int64_t"] * (2 * len(self.shape))

    def args(self, var):
        """C arguments passing buffer `var` as a contiguous row-major memref."""
        return [var, var, "0"] + [str(d) for d in self.shape] + \
            [str(s) for s in self.strides()]


# What the structure of a signature is made of. A string literal, "->" and the comparisons of an affine set match as a
# whole, so that a bracket in a string or the '>' of an arrow does not count as a bracket.
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|->|[<>]=|[()<>\[\]{},]|\s')
OPENING, CLOSING = frozenset("(<[{"), frozenset(")>]}")


def tokens(text):
    """Yields (token, its position, its nesting depth); a bracket and its partner have the same depth."""
    depth = 0
    for m in TOKEN.finditer(text):
        token = m.group()
        if token in CLOSING:
            depth -= 1
        yield token, m.start(), depth
        if token in OPENING:
            depth += 1


def split_top_level(text):
    """Returns (inside, rest) for text starting at an opening bracket, matching nesting."""
    for token, i, depth in tokens(text):
        if token in CLOSING and depth == 0:
            return text[1:i], text[i + 1:]
    raise ValueError("unbalanced function signature")


def split_list(text):
    """Splits text at its top-level commas and returns the stripped, non-empty parts."""
    parts, start = [], 0
    for token, i, depth in tokens(text):
        if token == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def first_type(text):
    """The type at the start of text, up to its first top-level space or '{' (before any
    attribute dictionary or location, or the function's body)."""
    for token, i, depth in tokens(text):
        if depth == 0 and (token.isspace() or token == "{"):
            return text[:i]
    return text


def tensor_types(items):
    """TensorTypes of a list of arguments ("%x: tensor<...> {attrs}") or results."""
    types = []
    for item in split_list(items):
        t = first_type(re.sub(r"^%[\w$.-]+\s*:\s*", "", item))
        if not (t.startswith("tensor<") and t.endswith(">")):
            raise ValueError(f"{t} is not a tensor; the entry function must take and return "
                             "only tensors")
        types.append(TensorType(t[len("tensor<"):-1]))
    return types


def parse_signature(text, start):
    """Returns (input types, result types) of the signature at text[start:]."""
    args, rest = split_top_level(text[start:])
    results = ""
    rest = rest.lstrip()
    if rest.startswith("->"):
        rest = rest[2:].lstrip()
        results = split_top_level(rest)[0] if rest.startswith("(") else first_type(rest)
    if "memref<" in args or "memref<" in results:
        raise ValueError("the entry function takes memrefs: emit_driver.py needs the "
                         "tensor-level module, before bufferization")
    return tensor_types(args), tensor_types(results)


# A string literal, or a public function up to its argument list, or up to the end of a line that breaks off before it.
FUNCTION = re.compile(r'"(?:[^"\\]|\\.)*"|func\.func(?:\s+public)?(?:\s+@("(?:[^"\\]|\\.)*"|[\w$.]+))?\s*(\(|$)')


def find_function(text):
    """The match of the first public function in text, outside string literals, or None."""
    return next((m for m in FUNCTION.finditer(text) if not m.group().startswith('"')), None)


def strip_comment(line):
    """line without its newline and its // comment, if it has one outside a string literal."""
    for m in re.finditer(r'"(?:[^"\\]|\\.)*"|//', line):
        if m.group() == "//":
            return line[:m.start()]
    return line.rstrip("\n")


def read_signature(path, function):
    """Returns (name, input types, result types) of the entry function."""
    public = {}  # name -> (text of its signature, offset of its argument list)
    with open(path) as f:
        for line in f:
            if "func.func" not in line:
                continue
            text = strip_comment(line)
            m = find_function(text)
            # A signature may span lines: read on up to the '{' of the function's attributes or body, which follows
            # its results.
            while m and not (m.group(2) and any(token == "{" and depth == 0
                                                for token, _, depth in tokens(text[m.end() - 1:]))):
                line = next(f, None)
                if line is None:
                    break
                text += " " + strip_comment(line)
                m = find_function(text)
            if m and m.group(1) and m.group(2):
                public[m.group(1).strip('"')] = (text, m.end() - 1)
    if function is None:
        if len(public) > 1:
            raise ValueError("several functions in the module; pass --function")
        function = next(iter(public), None)
    if function not in public:
        want = f"@{function}" if function else "public func.func"
        raise ValueError(f"{path}: no {want} found")
    if not re.fullmatch(r"[A-Za-z_]\w*", function):
        raise ValueError(f'@"{function}" is not a C identifier, so the driver cannot call it; '
                         "rename the function")
    return (function, *parse_signature(*public[function]))


def declared_tolerances(mlir):
    """(rtol, atol) from the file the exporter writes beside MODEL.mlir, or the defaults. Raises ValueError
    when that file holds something else than an object with numbers there."""
    path = mlir.with_suffix(".json")
    meta = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(meta, dict):
        raise ValueError("expected a JSON object")
    tolerances = meta.get("rtol", RTOL), meta.get("atol", ATOL)
    for key, x in zip(("rtol", "atol"), tolerances):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"{key} is {x!r}, not a number")
    return tolerances


def emit(name, inputs, results, compare_on, rtol, atol, bench=None, warmup=0):
    params = [p for t in inputs + results for p in t.params()]
    lines = [
        f"// Generated by frontends/common/emit_driver.py for @{name}. Do not edit.",
        '#include "driver_utils.h"',
        "",
        f"void {name}({', '.join(params)});",
        "",
        "int main(int argc, char **argv) {",
        "  MPI_Init(&argc, &argv);",
        "  int rank;",
        "  MPI_Comm_rank(MPI_COMM_WORLD, &rank);",
        "  if (argc < 2) {",
        '    fprintf(stderr, "usage: %s <data-prefix>\\n", argv[0]);',
        "    MPI_Abort(MPI_COMM_WORLD, 2);",
        "  }",
        "",
    ]
    for i, t in enumerate(inputs):
        lines.append(f"  {t.ctype} *in{i} = ({t.ctype} *)dh_read_raw(argv[1], \".in{i}.bin\", "
                     f"sizeof({t.ctype}), {t.numel});")
    for j, t in enumerate(results):
        lines += [
            f"  {t.ctype} *want{j} = ({t.ctype} *)dh_read_raw(argv[1], \".expected{j}.bin\", "
            f"sizeof({t.ctype}), {t.numel});",
            f"  {t.ctype} *out{j} = ({t.ctype} *)malloc(sizeof({t.ctype}) * {t.numel});",
            "  // sentinel: an element nothing writes reads as NaN (float), -1 (integer) or",
            "  // 0xff (bool), a mismatch except where an integer result is -1",
            f"  memset(out{j}, 0xff, sizeof({t.ctype}) * {t.numel});",
        ]
    call_args = [a for i, t in enumerate(inputs) for a in t.args(f"in{i}")] + \
        [a for j, t in enumerate(results) for a in t.args(f"out{j}")]
    call = f"{name}({', '.join(call_args)});"
    if bench is None:
        lines += ["", f"  {call}", "", "  int bad = 0;"]
    else:
        lines += [
            "",
            "  MPI_Barrier(MPI_COMM_WORLD);",
            "  double first_start = MPI_Wtime();",
            f"  {call}",
            "  double first_ms = (MPI_Wtime() - first_start) * 1e3;",
            "",
            "  int bad = 0;",
        ]
    guard = "dh_is_result_root(rank)" if compare_on == "root" else "1"
    lines.append(f"  if ({guard}) {{")
    compares = []
    for j, t in enumerate(results):
        if t.kind == "float":
            fn = "dh_compare" if t.ctype == "float" else "dh_compare_f64"
            tols = f"{c_literal(rtol, t.ctype)}, {c_literal(atol, t.ctype)}"
            compare = f"    bad += {fn}(out{j}, want{j}, {t.numel}, {tols});"
            lines += [compare, f"    dh_report_max_diff({j}, out{j}, want{j}, {t.numel}, "
                      f"sizeof({t.ctype}));"]
        else:
            compare = f"    bad += dh_compare_exact(out{j}, want{j}, sizeof({t.ctype}), {t.numel});"
            lines.append(compare)
        compares.append(compare)
    lines.append("  }")
    if bench is not None:
        if warmup:
            lines += [f"  for (int w = 0; w < {warmup}; w++)", f"    {call}"]
        lines += [
            "  dh_bench_t bench;",
            "  dh_bench_begin(&bench, first_ms);",
            f"  for (int it = 0; it < {bench}; it++) {{",
            "    double start = MPI_Wtime();",
            f"    {call}",
            "    dh_bench_add(&bench, (MPI_Wtime() - start) * 1e3);",
            "  }",
            "  dh_bench_end(rank, &bench);",
            *[f"  memset(out{j}, 0xff, sizeof({t.ctype}) * {t.numel});" for j, t in enumerate(results)],
            f"  {call}",
            f"  if ({guard}) {{",
            "    int first_bad = bad;",
            *compares,
            "    if (bad != first_bad)",
            '      printf("the mismatches above are of the call after the timed ones\\n");',
            "  }",
        ]
    for i in range(len(inputs)):
        lines.append(f"  free(in{i});")
    for j in range(len(results)):
        lines += [f"  free(out{j});", f"  free(want{j});"]
    lines += ["  return dh_finish(rank, bad);", "}", ""]
    return "\n".join(lines)


def c_literal(x, ctype):
    """C literal of type ctype (float or double) for x, an int or a float. The repr of a
    float always has a '.' or an exponent ("0.0", "1e-05"), which C needs before the f
    suffix: "0f" does not compile. A tolerance read from NAME.json may be an int."""
    x = float(x)
    return f"{x!r}f" if ctype == "float" else repr(x)


def write_whole(path, text):
    """Writes a file so that nobody sees a part of it: runs that share a directory may write and compile the same driver
    at the same time."""
    if path.exists() and not path.is_file():  # /dev/stdout
        path.write_text(text)
        return
    path = path.resolve()  # a link stays one
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mlir", type=pathlib.Path, help="tensor-level module")
    ap.add_argument("--function", help="entry function (default: the only public one)")
    ap.add_argument("-o", "--output", default="-", help="driver source (default: stdout)")
    ap.add_argument("--compare-on", choices=("root", "all"), default="root",
                    help="check results on logical node zero (default) or on every rank")
    ap.add_argument("--rtol", type=float, help="default: the model's, see above")
    ap.add_argument("--atol", type=float, help="default: the model's, see above")
    ap.add_argument("--bench", type=int, metavar="ITERS",
                    help="after the checked first call, time ITERS calls")
    ap.add_argument("--warmup", type=int, default=0, metavar="W",
                    help="with --bench, untimed calls before the timed ones (default 0)")
    args = ap.parse_args()
    if args.bench is not None and args.bench <= 0:
        sys.exit(f"emit_driver.py: error: --bench {args.bench} is not a positive number of calls")
    if args.bench is None and args.warmup:
        sys.exit("emit_driver.py: error: --warmup needs --bench")
    if args.warmup < 0:
        sys.exit(f"emit_driver.py: error: --warmup {args.warmup} is negative")
    try:
        rtol, atol = declared_tolerances(args.mlir)
    except (OSError, ValueError) as e:
        sys.exit(f"emit_driver.py: error: {args.mlir.with_suffix('.json')}: {e}")
    args.rtol = rtol if args.rtol is None else args.rtol
    args.atol = atol if args.atol is None else args.atol
    for flag, x in (("--rtol", args.rtol), ("--atol", args.atol)):
        if not math.isfinite(x) or x < 0:
            sys.exit(f"emit_driver.py: error: {flag} {x} is not a finite, non-negative number")
    try:
        name, inputs, results = read_signature(args.mlir, args.function)
    except (OSError, ValueError) as e:
        sys.exit(f"emit_driver.py: error: {e}")
    if not results:
        sys.exit(f"emit_driver.py: error: @{name} returns nothing to check")
    src = emit(name, inputs, results, args.compare_on, args.rtol, args.atol, args.bench,
               args.warmup)
    if args.output == "-":
        sys.stdout.write(src)
    else:
        write_whole(pathlib.Path(args.output), src)


if __name__ == "__main__":
    main()
