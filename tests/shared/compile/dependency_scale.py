"""Check the complete memory edge set on disjoint and alias-heavy schedules."""
import re
import subprocess
import sys
from itertools import combinations


def schedule(kind, count):
    yield '''#cpu = #dlti.target_device_spec<"type" = "node", "arch" = "x86_64", "cost" = 1.0 : f32, "node_id" = "node0", "gpu_count" = 0 : i32>
module attributes {dhir.target_devices = [#cpu]} {
  func.func @pairs() {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %two = arith.constant 2 : index
    %value = arith.constant 37 : i32'''
    if kind == 'nested':
        yield '''    scf.for %outer = %zero to %two step %one {
      scf.for %inner = %zero to %two step %one {'''
    if kind == 'dense':
        yield '    %base = memref.alloc() : memref<2xi32>'
    for i in range(count):
        if kind == 'dense':
            # Different SSA views, same address. Every WAW edge is required.
            yield f'    %a{i} = memref.subview %base[0] [2] [1] : memref<2xi32> to memref<2xi32, strided<[1]>>'
            ty = 'memref<2xi32, strided<[1]>>'
        else:
            ty = 'memref<2xi32>'
            yield f'    %a{i} = memref.alloc() : {ty}'
        yield f'''    %producer{i} = "dhir.task"(%a{i}) <{{target = #cpu, operandSegmentSizes = array<i32: 0, 1, 0, 0>, partitioned = false, outRanges = array<i64: 0, 2>}}> ({{
      scf.for %j = %zero to %two step %one {{
        memref.store %value, %a{i}[%j] : {ty}
      }}
      "dhir.yield"() : () -> ()
    }}) : ({ty}) -> !dhir.taskref'''
        if kind == 'dense':
            continue
        yield f'    %b{i} = memref.alloc() : {ty}'
        if kind == 'nested':
            output = f'%b{i}, %b{i}'
            attrs = f'shardGroup = {i+1} : i64, outputPartitionDims = array<i64: 0>, operandSegmentSizes = array<i32: 1, 1, 1, 0>'
            rep = f'{{repId = {i+1} : i64}}'
            types = f'{ty}, {ty}, {ty}'
        else:
            output = f'%b{i}'
            attrs = 'partitioned = false, operandSegmentSizes = array<i32: 1, 1, 0, 0>'
            rep = ''
            types = f'{ty}, {ty}'
        yield f'''    %consumer{i} = "dhir.task"(%a{i}, {output}) <{{target = #cpu, {attrs}, outRanges = array<i64: 0, 2>}}> ({{
      scf.for %j = %zero to %two step %one {{
        %x = memref.load %a{i}[%j] : {ty}
        memref.store %x, %b{i}[%j] : {ty}
      }}
      "dhir.yield"() : () -> ()
    }}) {rep} : ({types}) -> !dhir.taskref'''
    if kind == 'dense':
        yield '    memref.dealloc %base : memref<2xi32>'
    else:
        for i in range(count):
            yield f'    memref.dealloc %a{i} : memref<2xi32>'
            yield f'    memref.dealloc %b{i} : memref<2xi32>'
    if kind == 'nested':
        yield '      }\n    }'
    yield '    return\n  }\n}'


def check(kind, n, log):
    expected = (set(combinations(range(n), 2)) if kind == 'dense'
                else {(2*i, 2*i+1) for i in range(n)})
    matches = re.findall(r'Dependency \(memory\): Task (\d+) .*? -> Task (\d+) ', log)
    actual = {(int(a), int(b)) for a, b in matches}
    if actual != expected:
        raise ValueError(f'{kind} n={n}, missing {sorted(expected-actual)[:4]}, extra {sorted(actual-expected)[:4]}')
    levels, pairs = map(int, re.search(r'Scheduling complete: (\d+) levels, (\d+) candidate pairs', log).groups())
    tasks = int(re.search(r'Collected (\d+) tasks', log)[1])
    if (tasks, levels) != ((n, n) if kind == 'dense' else (2*n, 2)):
        raise ValueError(f'{kind} n={n}, got {tasks} tasks in {levels} levels')
    if kind != 'dense' and pairs > 4*n:
        raise ValueError(f'{kind} n={n}, {pairs} comparisons across {n} independent pairs')
    return pairs


if __name__ == '__main__':
    for kind in ('independent', 'nested', 'dense'):
        for n in (8, 64):
            result = subprocess.run([sys.argv[1], '--convert-std-to-dhir', '--convert-dhir-to-mpi',
                                     '--debug-depgraph', '-o', '/dev/null'], text=True,
                                    input='\n'.join(schedule(kind, n)), capture_output=True, timeout=30)
            if result.returncode:
                sys.exit(result.stderr[:2000])
            print(kind, n, check(kind, n, result.stderr))
