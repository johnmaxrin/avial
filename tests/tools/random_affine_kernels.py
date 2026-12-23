#!/usr/bin/env python3
"""Checks the affine path on random kernels: loop nests with varied bounds, steps, subscripts, ranks and statements,
compiled for MPI and compared with the same loops in C, which the driver runs serially.

  random_affine_kernels.py --seed 1 --count 40                  # 40 kernels on 1 and 3 ranks
  random_affine_kernels.py --seed 1 --count 40 --repeat 50      # 50 programs of 40 kernels: seeds 1 to 50
  random_affine_kernels.py --seed 7 --count 40 --shrink         # reduce each kernel that fails

A seed always gives the same kernels. All kernels of a seed are in one module and one program, which keeps a run short.
The program calls each kernel with several values of its size arguments. The exit status is 0 only if every program
compiles and gives the serial results on every number of ranks; one that fails is an error even if each of its kernels
passes by itself. Each seed's kernels.mlir and driver.c stay in the output directory (--out), and with --shrink also a
small module for each kernel that fails. The compiler, tools and flags are those of build_and_run_mpi.sh (env.sh).
"""
import argparse
import copy
import os
import random
import re
import signal
import subprocess
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
CONFIGS = os.path.join(os.path.dirname(TOOLS), "configs")
STAGES = ("--affine-to-dhir --std-to-dhir --lower-replicate --task-parallel-min-work=0 --lower-converge --dhir-to-mpi "
          "--lower-to-llvm")

# The buffers every kernel takes, and one it may allocate. All values are f32, at first small multiples of 1/4.
SHAPES = {"a": (12, 5), "b": (12, 5), "c": (12,), "d": (12, 3, 4), "e": (12,), "f": (7, 2, 3, 2), "t": (12, 5)}
ARGS = "abcdef"
LOCAL = "t"
# The values of the arguments %n0 and %n1 in each call of a kernel. In the last one, most loops up to them are empty.
SIZES = ((9, 4), (2, 5), (0, 0))


class Loop:
    """for iv = lower to upper step step. A bound is a list of terms (see Subscript) of which the lower bound is the
    largest and the upper bound the smallest."""

    def __init__(self, iv, lower, upper, step, body):
        self.iv, self.lower, self.upper, self.step, self.body = iv, lower, upper, step, body


class If:
    """The body runs if `term` >= 0."""

    def __init__(self, term, body):
        self.term, self.body = term, body


class Store:
    """target[subscripts] = (sum of the terms) * 0.5. A term is an access (buffer, subscripts) or a loop's index.
    With `plain`, the accesses are memref.load and memref.store."""

    def __init__(self, target, terms, plain):
        self.target, self.terms, self.plain = target, terms, plain


class Sum:
    """An affine.for with iter_args: target += the sum of source over the iterations of `loop`, which has no body."""

    def __init__(self, target, source, loop):
        self.target, self.source, self.loop = target, source, loop


class Subscript:
    """An affine expression: the sum of coefficient * variable, plus a constant. Variables are loop indices and the
    size arguments n0 and n1."""

    def __init__(self, coefficients, constant=0):
        self.coefficients = {v: c for v, c in coefficients.items() if c}
        self.constant = constant

    def text(self, name):
        parts = [name(v) if c == 1 else f"{name(v)} * {c}" for v, c in self.coefficients.items()]
        if self.constant or not parts:
            parts.append(str(self.constant))
        return " + ".join(parts).replace("+ -", "- ")

    def interval(self, ranges):
        low = high = self.constant
        for v, c in self.coefficients.items():
            ends = [c * x for x in ranges[v]]
            low, high = low + min(ends), high + max(ends)
        return low, high


class Generator:
    def __init__(self, rng):
        self.rng = rng
        self.ivs = 0
        # In most loops outside a time loop or directly in one, the statements write rows picked by the loop's index
        # `row_iv`, of the buffers `written`, and read only such rows of these: loops that can be split.
        self.row_iv, self.written = None, ""

    def kernel(self):
        self.ivs = 0
        self.in_time_loop = False
        # The values each variable takes
        self.ranges = {f"n{i}": (min(values), max(values)) for i, values in enumerate(zip(*SIZES))}
        self.dynamic_rows = self.rng.random() < 0.5
        self.use_local = self.rng.random() < 0.4
        body = []
        if self.use_local:  # Give it contents.
            i, j = self.new_iv(), self.new_iv()
            store = Store(("t", [Subscript({i: 1}), Subscript({j: 1})]),
                          [("a", [Subscript({i: -1}, 11), Subscript({j: 1})])], False)
            body.append(Loop(i, [Subscript({})], [Subscript({}, 12)], 1,
                             [Loop(j, [Subscript({})], [Subscript({}, 5)], 1, [store])]))
        for _ in range(self.rng.choice([1, 1, 2, 2, 3, 4])):
            body.append(self.time_loop() if self.rng.random() < 0.35 else self.statement([], 0))
        return {"body": body, "dynamic_rows": self.dynamic_rows, "local": self.use_local}

    def new_iv(self):
        self.ivs += 1
        return f"i{self.ivs}"

    def time_loop(self):
        iv = self.new_iv()
        first, count, step = self.rng.choice([0, 0, 0, 1]), self.rng.choice([1, 2, 3]), self.rng.choice([1, 1, 1, 2])
        end = Subscript({}, first + count * step)
        if self.rng.random() < 0.2:
            end = Subscript({"n1": 1}, -1)
        self.ranges[iv] = (first, max(first, end.interval(self.ranges)[1] - 1))
        self.in_time_loop = True
        body = [self.loop([iv], 1) for _ in range(self.rng.choice([1, 2, 2, 3]))]
        self.in_time_loop = False
        if self.rng.random() < 0.25:
            body.insert(self.rng.randrange(len(body) + 1), self.store([iv]))
        return Loop(iv, [Subscript({}, first)], [end], step, body)

    def statement(self, ivs, depth):
        if depth < 3 and self.rng.random() < (0.9 if depth == 0 else 0.55):
            return self.loop(ivs, depth)
        if self.rng.random() < 0.08:
            return self.sum(ivs)
        return self.store(ivs)

    def loop(self, ivs, depth, body=None):
        rng = self.rng
        iv = self.new_iv()
        lower, upper = [Subscript({}, rng.choice([0, 0, 0, 0, 1, 2]))], [Subscript({}, rng.choice([3, 5, 7, 12, 12]))]
        kind = rng.random()
        if kind < 0.12:
            upper = [Subscript({"n0": 1}, rng.choice([-1, 0, 0, 1, 3]))]
        elif kind < 0.17:
            lower = [Subscript({"n1": 1}, rng.choice([0, 1, 2]))]
        elif kind < 0.30 and ivs:
            upper = [Subscript({rng.choice(ivs): 1}, rng.choice([0, 1, 2]))]
        elif kind < 0.40 and ivs:
            lower = [Subscript({rng.choice(ivs): 1}, rng.choice([0, 1]))]
        elif kind < 0.45:
            upper.append(Subscript({rng.choice(["n0", "n1"]): 1}, 1))
        if rng.random() < 0.05:
            lower.append(Subscript({"n1": 1}, -3))
        low = max(term.interval(self.ranges)[0] for term in lower)
        high = min(term.interval(self.ranges)[1] for term in upper) - 1
        self.ranges[iv] = (low, max(low, high))
        loop = Loop(iv, lower, upper, rng.choice([1, 1, 1, 1, 2, 3, 5]), [])
        if body is None:
            inner = ivs + [iv]
            is_outer = depth == 0 or (depth == 1 and self.in_time_loop)
            if is_outer:
                self.row_iv = iv if rng.random() < 0.75 else None
                self.written = "".join(self.buffer() for _ in range(2)) if self.row_iv else ""
            loop.body = [self.statement(inner, depth + 1) for _ in range(rng.choice([1, 1, 1, 2, 3]))]
            if rng.random() < 0.12:
                loop.body = [If(self.condition(inner), loop.body)]
            if is_outer:
                self.row_iv, self.written = None, ""
        return loop

    def condition(self, ivs):
        iv = self.rng.choice(ivs)
        low, high = self.ranges[iv]
        middle = self.rng.randint(low, high)
        return Subscript({iv: 1}, -middle) if self.rng.random() < 0.5 else Subscript({iv: -1}, middle)

    def subscript(self, size, ivs, is_row):
        """A random expression that stays in [0, size)."""
        rng = self.rng
        for _ in range(20):
            kind = rng.random()
            if is_row and ivs and kind < 0.55:
                expr = Subscript({ivs[0] if rng.random() < 0.5 else rng.choice(ivs): 1})
            elif ivs and kind < 0.9:
                iv = rng.choice(ivs)
                other = rng.choice(ivs)
                expr = rng.choice([
                    Subscript({iv: 1}),
                    Subscript({iv: 1}, rng.choice([-2, -1, 1, 2, 3])),
                    Subscript({iv: -1}, size - 1),
                    Subscript({iv: 2}, rng.choice([0, 1])),
                    Subscript({iv: 1, other: 1}) if iv != other else Subscript({iv: 1}),
                    Subscript({iv: 1, other: -1}, rng.choice([0, 4])) if iv != other else Subscript({iv: 1}),
                    Subscript({"n0": 1, iv: -1}, -1),
                ])
            else:
                expr = Subscript({}, rng.randrange(size))
            low, high = expr.interval(self.ranges)
            if low >= 0 and high < size:
                return expr
        return Subscript({}, rng.randrange(size))

    def access(self, name, ivs):
        subscripts = [self.subscript(size, ivs, i == 0) for i, size in enumerate(SHAPES[name])]
        if name in self.written and self.ranges[self.row_iv][1] < SHAPES[name][0]:
            subscripts[0] = Subscript({self.row_iv: 1})
        return name, subscripts

    def target(self, ivs):
        return self.access(self.rng.choice(self.written) if self.written else self.buffer(), ivs)

    def buffer(self):
        return self.rng.choice("aabbccdef" + (LOCAL * 2 if self.use_local else ""))

    def store(self, ivs):
        target = self.target(ivs)
        terms = [self.access(self.buffer(), ivs) for _ in range(self.rng.choice([1, 1, 2, 3]))]
        if self.rng.random() < 0.4:
            terms.append(target)
        if ivs and self.rng.random() < 0.25:
            terms.append(self.rng.choice(ivs))
        return Store(target, terms, self.rng.random() < 0.08)

    def sum(self, ivs):
        loop = self.loop(ivs, 3, body=[])
        return Sum(self.target(ivs), self.access(self.buffer(), ivs + [loop.iv]), loop)


class MlirWriter:
    def __init__(self, kernel):
        self.kernel = kernel
        self.values = 0

    def type(self, name):
        shape = [str(size) for size in SHAPES[name]]
        if self.kernel["dynamic_rows"] and name != LOCAL:
            shape[0] = "?"
        return f"memref<{'x'.join(shape)}xf32>"

    def value(self):
        self.values += 1
        return f"%v{self.values}"

    @staticmethod
    def operand(variable):
        return f"symbol(%{variable})" if variable.startswith("n") else f"%{variable}"

    def map(self, terms):
        used = sorted({v for term in terms for v in term.coefficients})
        names = {v: f"d{i}" for i, v in enumerate(used)}
        results = ", ".join(term.text(names.get) for term in terms)
        return (f"affine_map<({', '.join(names.values())}) -> ({results})>"
                f"({', '.join('%' + v for v in used)})")

    def bound(self, terms, combine):
        if len(terms) == 1 and not terms[0].coefficients:
            return str(terms[0].constant)
        return (combine + " " if len(terms) > 1 else "") + self.map(terms)

    def header(self, loop, extra=""):
        step = f" step {loop.step}" if loop.step != 1 else ""
        return (f"affine.for %{loop.iv} = {self.bound(loop.lower, 'max')} to {self.bound(loop.upper, 'min')}{step}"
                f"{extra} {{")

    def subscripts(self, access):
        return f"%{access[0]}[{', '.join(e.text(self.operand) for e in access[1])}] : {self.type(access[0])}"

    def plain_subscripts(self, access, indent, lines):
        indices = []
        for expr in access[1]:
            index = self.value()
            lines.append(f"{indent}{index} = affine.apply {self.map([expr])}")
            indices.append(index)
        return f"%{access[0]}[{', '.join(indices)}] : {self.type(access[0])}"

    def add(self, x, y, indent, lines):
        result = self.value()
        lines.append(f"{indent}{result} = arith.addf {x}, {y} : f32")
        return result

    def lines(self, node, indent):
        inner = indent + "  "
        if isinstance(node, Loop):
            body = [line for n in node.body for line in self.lines(n, inner)]
            return [indent + self.header(node), *body, indent + "}"]
        if isinstance(node, If):
            body = [line for n in node.body for line in self.lines(n, inner)]
            used = sorted(node.term.coefficients)
            names = {v: f"d{i}" for i, v in enumerate(used)}
            condition = (f"affine_set<({', '.join(names.values())}) : ({node.term.text(names.get)} >= 0)>"
                         f"({', '.join('%' + v for v in used)})")
            return [f"{indent}affine.if {condition} {{", *body, indent + "}"]
        lines = []
        if isinstance(node, Sum):
            total, carried, loaded = self.value(), self.value(), self.value()
            lines.append(indent + total + " = " +
                         self.header(node.loop, f" iter_args({carried} = %zero) -> (f32)"))
            lines.append(f"{inner}{loaded} = affine.load {self.subscripts(node.source)}")
            lines.append(f"{inner}affine.yield {self.add(carried, loaded, inner, lines)} : f32")
            lines.append(indent + "}")
            old = self.value()
            lines.append(f"{indent}{old} = affine.load {self.subscripts(node.target)}")
            new = self.add(old, total, indent, lines)
            lines.append(f"{indent}affine.store {new}, {self.subscripts(node.target)}")
            return lines
        result = None
        for term in node.terms:
            value = self.value()
            if isinstance(term, str):
                integer = self.value()
                lines.append(f"{indent}{integer} = arith.index_cast %{term} : index to i32")
                lines.append(f"{indent}{value} = arith.sitofp {integer} : i32 to f32")
            elif node.plain:
                access = self.plain_subscripts(term, indent, lines)
                lines.append(f"{indent}{value} = memref.load {access}")
            else:
                lines.append(f"{indent}{value} = affine.load {self.subscripts(term)}")
            result = value if result is None else self.add(result, value, indent, lines)
        half = self.value()
        lines.append(f"{indent}{half} = arith.mulf {result}, %half : f32")
        if node.plain:
            access = self.plain_subscripts(node.target, indent, lines)
            lines.append(f"{indent}memref.store {half}, {access}")
        else:
            lines.append(f"{indent}affine.store {half}, {self.subscripts(node.target)}")
        return lines

    def text(self, name):
        args = [f"%{b}: {self.type(b)}" for b in ARGS] + [f"%n{i}: index" for i in range(len(SIZES[0]))]
        lines = [f"func.func @{name}({', '.join(args)}) {{", "  %half = arith.constant 5.0e-01 : f32",
                 "  %zero = arith.constant 0.0 : f32"]
        if self.kernel["local"]:
            lines.append(f"  %{LOCAL} = memref.alloc() : {self.type(LOCAL)}")
        for node in self.kernel["body"]:
            lines += self.lines(node, "  ")
        if self.kernel["local"]:
            lines.append(f"  memref.dealloc %{LOCAL} : {self.type(LOCAL)}")
        return "\n".join(lines + ["  return", "}"])


def c_access(access):
    return access[0] + "".join(f"[{expr.text(str)}]" for expr in access[1])


def c_bound(terms, larger):
    text = terms[0].text(str)
    for term in terms[1:]:
        text = f"{'MAX' if larger else 'MIN'}({text}, {term.text(str)})"
    return text


def c_header(loop):
    return (f"for (int64_t {loop.iv} = {c_bound(loop.lower, True)}; {loop.iv} < {c_bound(loop.upper, False)}; "
            f"{loop.iv} += {loop.step})")


def c_lines(node, indent):
    if isinstance(node, (Loop, If)):
        head = c_header(node) if isinstance(node, Loop) else f"if ({node.term.text(str)} >= 0)"
        return [f"{indent}{head} {{", *(line for n in node.body for line in c_lines(n, indent + "  ")), indent + "}"]
    if isinstance(node, Sum):
        return [f"{indent}{{", f"{indent}  float sum = 0;", f"{indent}  {c_header(node.loop)}",
                f"{indent}    sum += {c_access(node.source)};", f"{indent}  {c_access(node.target)} += sum;",
                f"{indent}}}"]
    # One term at a time, in the order of the MLIR, so that both round the same way.
    terms = " + ".join(f"(float){t}" if isinstance(t, str) else c_access(t) for t in node.terms)
    return [f"{indent}{c_access(node.target)} = ({terms}) * 0.5f;"]


def driver(kernels):
    def dims(name):
        return "".join(f"[{size}]" for size in SHAPES[name])

    def memref_args(name):
        strides, stride = [], 1
        for size in reversed(SHAPES[name]):
            strides.insert(0, stride)
            stride *= size
        return ", ".join(["(float *)" + name] * 2 + [str(x) for x in (0, *SHAPES[name], *strides)])

    params = ", ".join([", ".join(["float *"] * 2 + ["int64_t"] * (1 + 2 * len(SHAPES[b]))) for b in ARGS] +
                       ["int64_t"] * len(SIZES[0]))
    call = ", ".join([memref_args(b) for b in ARGS] + [f"n{i}" for i in range(len(SIZES[0]))])
    lines = ['#include "driver_utils.h"', "#pragma STDC FP_CONTRACT OFF",
             "#define MAX(x, y) ((x) > (y) ? (x) : (y))", "#define MIN(x, y) ((x) < (y) ? (x) : (y))",
             f"static const int64_t sizes[][{len(SIZES[0])}] = " +
             "{" + ", ".join("{" + ", ".join(map(str, values)) + "}" for values in SIZES) + "};",
             "static int64_t " + ", ".join(f"n{i}" for i in range(len(SIZES[0]))) + ";",
             "typedef struct { float " + ", ".join(b + dims(b) for b in ARGS) + "; } buffers;",
             "static buffers x, want;"]
    for i, kernel in enumerate(kernels):
        lines.append(f"void kernel{i}({params});")
        lines.append(f"static void serial{i}(void) {{")
        lines += [f"  float (*{b}){dims(b)[dims(b).index(']') + 1:]} = x.{b};" if len(SHAPES[b]) > 1 else
                  f"  float *{b} = x.{b};" for b in ARGS]
        if kernel["local"]:
            lines.append(f"  static float {LOCAL}{dims(LOCAL)};")
        for node in kernel["body"]:
            lines += c_lines(node, "  ")
        lines.append("}")
    lines.append("static void init(void) {")
    for i, b in enumerate(ARGS):
        lines.append(f"  dh_pattern((float *)x.{b}, sizeof x.{b} / sizeof(float), {7 + 2 * i}, {53 + 6 * i});")
    lines.append("}")
    lines.append("static const struct { void (*kernel)(" + params + "); void (*serial)(void); } kernels[] = {")
    lines += [f"  {{kernel{i}, serial{i}}}," for i in range(len(kernels))]
    lines.append("};")
    lines.append("""
// A buffer's elements that differ, bit by bit: a kernel may compute infinities.
static int differs(const char *name, const float *got, const float *want, size_t n) {
  int wrong = 0;
  for (size_t i = 0; i < n; i++)
    wrong += memcmp(got + i, want + i, sizeof *got) != 0 && !(got[i] != got[i] && want[i] != want[i]);
  if (wrong)
    printf(" %s: %d elements;", name, wrong);
  return wrong;
}

int main(int argc, char **argv) {
  int rank, bad = 0;
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  for (int run = 0; run < (int)(sizeof kernels / sizeof *kernels * NUM_SIZES); run++) {
    int k = run / NUM_SIZES;
    SET_SIZES
    init();
    kernels[k].serial();
    want = x;
    init();
    float *a = (float *)x.a, *b = (float *)x.b, *c = x.c, *d = (float *)x.d, *e = x.e, *f = (float *)x.f;
    kernels[k].kernel(CALL);
    if (rank != 0 || !memcmp(&x, &want, sizeof x))
      continue;
    int wrong = 0;""".replace("CALL", call.replace("(float *)", "")).replace("NUM_SIZES", str(len(SIZES))).replace(
        "SET_SIZES", " ".join(f"n{i} = sizes[run % {len(SIZES)}][{i}];" for i in range(len(SIZES[0])))))
    for b in ARGS:
        lines.append(f'    wrong += differs("{b}", (float *)x.{b}, (float *)want.{b}, sizeof x.{b} / sizeof(float));')
    lines.append("""    if (wrong)
      printf(" in WRONG kernel %d, sizes %d, %d\\n", k, (int)n0, (int)n1);
    bad |= wrong != 0;
  }
  return dh_finish(rank, bad);
}""")
    return "\n".join(lines) + "\n"


class Runner:
    def __init__(self, options):
        self.options = options
        impl = os.environ.get("DHIR_MPI_IMPL") or subprocess.run(
            ["bash", os.path.join(TOOLS, "mpi_impl.sh")], capture_output=True, text=True).stdout.strip()
        self.env = {**os.environ, "DHIR_PIPELINE": f"--mpi-impl={impl or 'openmpi'} {STAGES}"}

    def execute(self, command):
        """The exit status of a command, or "a timeout", and its output."""
        # In a session of its own: a timeout must also end the compiler or the ranks that the script started.
        process = subprocess.Popen(command, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   errors="replace", start_new_session=True)
        try:
            output, _ = process.communicate(timeout=self.options.timeout)
            return process.returncode, output
        except subprocess.TimeoutExpired:
            for sent in signal.SIGTERM, signal.SIGKILL:  # On the first one, mpirun ends its ranks.
                os.killpg(process.pid, sent)
                try:
                    return "a timeout", process.communicate(timeout=10)[0]
                except subprocess.TimeoutExpired:
                    pass
            return "a timeout", ""

    def run(self, kernels, directory):
        """How the kernels fail: a dict from the number of each one that does to "a wrong result" or, if its program
        did not compile, crashed or hung, "no result". Also the output of the runs that failed: if it is not empty but
        the dict is, the kernels fail only together."""
        os.makedirs(directory, exist_ok=True)
        source, c_source = os.path.join(directory, "kernels.mlir"), os.path.join(directory, "driver.c")
        with open(source, "w") as f:
            f.write("\n\n".join(MlirWriter(k).text(f"kernel{i}") for i, k in enumerate(kernels)) + "\n")
        with open(c_source, "w") as f:
            f.write(driver(kernels))
        failed, log = {}, ""
        for np, config in self.options.runs:
            status, output = self.execute(["bash", os.path.join(TOOLS, "build_and_run_mpi.sh"), source, "--driver",
                                           c_source, "--np", str(np), "--config", config])
            if status == 0:
                continue
            found = {int(k): "a wrong result" for k in re.findall(r"WRONG kernel (\d+)", output)}
            if not found:  # One that is not compiled, crashes or hangs hides the others.
                found = {0: "no result"} if len(kernels) == 1 else self.halves(kernels, directory)
            failed = {**found, **failed}
            shown = [line for line in output.splitlines()
                     if "remark" not in line and re.search(r"WRONG|rror|ignal|rank", line)]
            log += f"{np} ranks, {os.path.basename(config)}: exit status {status}\n" + "\n".join(shown[:20]) + "\n"
        return failed, log

    def halves(self, kernels, directory):
        middle = len(kernels) // 2
        first, _ = self.run(kernels[:middle], directory + "/0")
        second, _ = self.run(kernels[middle:], directory + "/1")
        return {**first, **{middle + k: how for k, how in second.items()}}

    def shrink(self, kernel, how, directory):
        """The kernel, simplified (simpler_kernels) as long as it still fails in the same way (run)."""
        changed = True
        while changed:
            changed = False
            for smaller in simpler_kernels(kernel):
                if self.run([smaller], directory)[0].get(0) == how:
                    kernel, changed = smaller, True
                    break
        return kernel


def bodies(kernel):
    """Every list of statements in the kernel."""
    found, work = [], [kernel["body"]]
    while work:
        body = work.pop()
        found.append(body)
        work += [node.body for node in body if isinstance(node, (Loop, If))]
    return found


def uses_local(node):
    if isinstance(node, (Loop, If)):
        return any(uses_local(n) for n in node.body)
    if isinstance(node, Sum):
        return LOCAL in (node.target[0], node.source[0])
    return node.target[0] == LOCAL or any(term[0] == LOCAL for term in node.terms)


def simpler_kernels(kernel):
    """The kernel with one part of it removed or simplified, the largest parts first."""
    if kernel["local"] and not any(uses_local(node) for node in kernel["body"][1:]) and len(kernel["body"]) > 1:
        yield {**kernel, "body": kernel["body"][1:], "local": False}

    def edit(change, body_index, i):
        smaller = copy.deepcopy(kernel)
        body = bodies(smaller)[body_index]
        return smaller if change(body, i) is not False else None

    def remove(body, i):
        if len(body) == 1:
            return False
        del body[i]

    def unwrap(body, i):
        if not isinstance(body[i], If):
            return False
        body[i:i + 1] = body[i].body

    def unit_step(body, i):
        if not isinstance(body[i], Loop) or body[i].step == 1:
            return False
        body[i].step = 1

    def fewer_terms(body, i):
        if not isinstance(body[i], Store) or len(body[i].terms) == 1:
            return False
        body[i].terms.pop()

    def affine_ops(body, i):
        if not isinstance(body[i], Store) or not body[i].plain:
            return False
        body[i].plain = False

    for change in (remove, unwrap, fewer_terms, unit_step, affine_ops):
        for body_index, body in enumerate(bodies(kernel)):
            for i in range(len(body)):
                # Without its first loop, a kernel would read a local buffer that nothing has written yet.
                if change is remove and kernel["local"] and body_index == 0 and i == 0:
                    continue
                smaller = edit(change, body_index, i)
                if smaller:
                    yield smaller
    if kernel["dynamic_rows"]:
        yield {**kernel, "dynamic_rows": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1, help="the first seed (default 1)")
    parser.add_argument("--count", type=int, default=40, help="kernels per seed (default 40)")
    parser.add_argument("--repeat", type=int, default=1, help="the number of seeds, for longer runs (default 1)")
    parser.add_argument("--np", default="1,3", help="numbers of ranks, separated by commas (default 1,3)")
    parser.add_argument("--costs", action="store_true", help="also run on 4 ranks whose nodes have different costs")
    parser.add_argument("--shrink", action="store_true", help="reduce each kernel that fails")
    parser.add_argument("--out", default="random_affine_kernels.out", help="output directory")
    parser.add_argument("--timeout", type=int, default=120, help="seconds one program may take to build and run")
    options = parser.parse_args()
    options.runs = [(int(np), os.path.join(CONFIGS, f"system_config_{np}_cpu.json")) for np in options.np.split(",")]
    if options.costs:
        options.runs.append((4, os.path.join(CONFIGS, "system_config_4_cpu_with_costs.json")))

    runner = Runner(options)
    failures = 0
    for seed in range(options.seed, options.seed + options.repeat):
        rng = random.Random(seed)
        kernels = [Generator(rng).kernel() for _ in range(options.count)]
        directory = os.path.abspath(os.path.join(options.out, f"seed{seed}"))
        failed, log = runner.run(kernels, directory)
        if not log:
            print(f"seed {seed}: {len(kernels)} of {len(kernels)} kernels pass", flush=True)
            continue
        failures += 1
        print(f"seed {seed} FAILS: " + (f"{len(failed)} of {len(kernels)} kernels fail" if failed else
                                        "its kernels pass in smaller programs, but not in one"), flush=True)
        print(log, end="")
        for k in sorted(failed):
            kernel, where = kernels[k], os.path.join(directory, f"kernel{k}")
            if options.shrink:
                kernel = runner.shrink(kernel, failed[k], where)
                _, log = runner.run([kernel], where)
                print(log, end="")
            print(f"seed {seed}, kernel {k}:\n{MlirWriter(kernel).text(f'kernel{k}')}\n", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
