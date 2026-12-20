#!/usr/bin/env python3
"""Prints a function with a chain of N element-wise linalg.add over freshly allocated buffers, each op reading the
previous op's output: N tasks per node and N task levels after dhir-to-mpi. Used to check that compile time grows
linearly with the number of ops (tests/linalg/compile/compile_time_chain.test).

Usage: gen_linalg_chain.py N > chain.mlir
"""
import sys

n = int(sys.argv[1])
print("func.func @chain(%in: memref<64xf32>, %out: memref<64xf32>) {")
prev = "%in"
for k in range(n):
    buf = "%out" if k == n - 1 else f"%b{k}"
    if k != n - 1:
        print(f"  {buf} = memref.alloc() : memref<64xf32>")
    print(f"  linalg.add ins({prev}, {prev} : memref<64xf32>, memref<64xf32>) outs({buf} : memref<64xf32>)")
    prev = buf
print("  return")
print("}")
