#!/usr/bin/env python3
"""Generate the MPI C driver that runs a model's entry function and checks it.

  emit_driver.py MODEL.mlir [--function NAME] -o driver.c

MODEL.mlir is the tensor-level module a frontend writes. Its entry function's
signature gives the calling convention after bufferization as the tests do it
(`--one-shot-bufferize=bufferize-function-boundaries
--buffer-results-to-out-params=modify-public-functions=true`): every input and
then every result is passed as a memref descriptor (allocated and aligned
pointers, offset, sizes, strides), results as trailing out-params.

The driver takes a data prefix P (`prog P`), reads input i from P.in<i>.bin,
calls the function, and compares result j with P.expected<j>.bin, on rank 0
(--compare-on root, where DHIR gathers results) or on every rank. It prints
each result's largest absolute difference and exits non-zero on a mismatch.
Only static shapes are supported.
"""
import argparse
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
    def __init__(self, text):
        self.text = text
        *dims, self.elem = text.split("x") if "x" in text else [text]
        if any(d == "?" for d in dims):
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


def split_top_level(text, open_ch="(", close_ch=")"):
    """Returns (inside, rest) for text starting at open_ch, matching nesting."""
    depth = 0
    for i, ch in enumerate(text):
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
            if depth == 0:
                return text[1:i], text[i + 1:]
    raise ValueError("unbalanced function signature")


def parse_signature(line, start):
    """Returns (input types, result types) of the signature at line[start:]."""
    args, rest = split_top_level(line[start:])
    results = ""
    rest = rest.lstrip()
    if rest.startswith("->"):
        rest = rest[2:].lstrip()
        results = split_top_level(rest)[0] if rest.startswith("(") \
            else rest.split(" {")[0].split(" attributes")[0]
    if "memref<" in args or "memref<" in results:
        raise ValueError("the entry function takes memrefs: emit_driver.py needs the "
                         "tensor-level module, before bufferization")
    types = lambda s: [TensorType(t) for t in re.findall(r"tensor<([^<>]*)>", s)]
    return types(args), types(results)


def read_signature(path, function):
    """Returns (name, input types, result types) of the entry function."""
    pattern = re.compile(r"func\.func\s+(?:public\s+)?@([\w$.]+)\(")
    public = {}  # name -> (line, offset of its argument list)
    with open(path) as f:
        for line in f:
            if "func.func" not in line or "private" in line.split("@")[0]:
                continue
            m = pattern.search(line)
            if m:
                public[m.group(1)] = (line, m.end() - 1)
    if function is None:
        if len(public) > 1:
            raise ValueError("several functions in the module; pass --function")
        function = next(iter(public), None)
    if function not in public:
        want = f"@{function}" if function else "a public func.func"
        raise ValueError(f"{path}: no {want} found")
    return (function, *parse_signature(*public[function]))


def emit(name, inputs, results, compare_on, rtol, atol):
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
            f"  // sentinel: an element nothing writes is a mismatch",
            f"  memset(out{j}, 0xff, sizeof({t.ctype}) * {t.numel});",
        ]
    call_args = [a for i, t in enumerate(inputs) for a in t.args(f"in{i}")] + \
        [a for j, t in enumerate(results) for a in t.args(f"out{j}")]
    lines += ["", f"  {name}({', '.join(call_args)});", "", "  int bad = 0;"]
    guard = "rank == 0" if compare_on == "root" else "1"
    lines.append(f"  if ({guard}) {{")
    for j, t in enumerate(results):
        if t.kind == "float":
            fn = "dh_compare" if t.ctype == "float" else "dh_compare_f64"
            lines.append(f"    bad += {fn}(out{j}, want{j}, {t.numel}, {rtol}, {atol});")
            lines.append(f"    dh_report_max_diff({j}, out{j}, want{j}, {t.numel}, "
                         f"sizeof({t.ctype}));")
        else:
            lines.append(f"    bad += dh_compare_exact(out{j}, want{j}, sizeof({t.ctype}), "
                         f"{t.numel});")
    lines.append("  }")
    for i in range(len(inputs)):
        lines.append(f"  free(in{i});")
    for j in range(len(results)):
        lines += [f"  free(out{j});", f"  free(want{j});"]
    lines += ["  return dh_finish(rank, bad);", "}", ""]
    return "\n".join(lines)


def c_float(x):
    """C float literal for x. repr always has a '.' or an exponent ("0.0", "1e-05"),
    which C needs before the f suffix: "0f" and "1f" do not compile."""
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError(f"tolerance {x} is not finite")
    return f"{x!r}f"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mlir", type=pathlib.Path, help="tensor-level module")
    ap.add_argument("--function", help="entry function (default: the only public one)")
    ap.add_argument("-o", "--output", default="-", help="driver source (default: stdout)")
    ap.add_argument("--compare-on", choices=("root", "all"), default="root",
                    help="ranks that check the results (default: root)")
    ap.add_argument("--rtol", type=float, default=RTOL)
    ap.add_argument("--atol", type=float, default=ATOL)
    args = ap.parse_args()
    try:
        name, inputs, results = read_signature(args.mlir, args.function)
    except (OSError, ValueError) as e:
        sys.exit(f"emit_driver.py: error: {e}")
    if not results:
        sys.exit(f"emit_driver.py: error: @{name} returns nothing to check")
    src = emit(name, inputs, results, args.compare_on, c_float(args.rtol), c_float(args.atol))
    if args.output == "-":
        sys.stdout.write(src)
    else:
        pathlib.Path(args.output).write_text(src)


if __name__ == "__main__":
    main()
