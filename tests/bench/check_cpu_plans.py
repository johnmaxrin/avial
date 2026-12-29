#!/usr/bin/env python3
"""Check consistency across CPU lowering stages and report optimization decisions.

Derive the placement and worker checks from the plan the compiler selected.
Run after check_lowering.py. The per-plan CSV goes beside translation.csv.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
import subprocess

from check_lowering import ROOT, STAGES
from kernels import verified_corpus

RANKS = (1, 2, 4)


def require(value, message):
    if not value:
        raise ValueError(message)


def regions(text, op):
    # The generic DHIR printer closes a region at its opening indentation.
    pattern = rf'^([ ]*)([^\n]*"dhir\.{op}"\([^\n]*)\n(.*?)^\1\}}\) ([^\n]*)$'
    for _, header, body, attrs in re.findall(pattern, text, re.M | re.S):
        require('memref.store' in body and 'scf.' in body, f'empty {op} body')
        yield header, body, attrs


def fast_arm(mid):
    # An extent check may be conjoined with the all-rank vote. Follow
    # only positive conjunctions in the same block up to the branch.
    vote = re.search(r'^( +)mpi\.allreduce\(%\w+, (%\w+), MPI_MIN, .*\n'
                     r'\1(%\w+) = memref\.load \2\[.*\n(?:\1memref\.dealloc .*\n)*'
                     r'\1(%\w+) = arith\.constant 0 : i32\n'
                     r'\1(%\w+) = arith\.cmpi ne, \3, \4 : i32\n', mid, re.M)
    require(vote, 'missing dominating rank vote')
    indent = vote[1]
    agreed = {vote[5]}
    pos = vote.end()
    for line in mid[pos:].splitlines(keepends=True):
        require(line.startswith(indent) and not line[len(indent)].isspace(),
                'rank vote escaped its block')
        pos += len(line)
        op = line.strip()
        branch = re.fullmatch(r'(?:%[\w:]+ = )?scf\.if (%\w+) .*\{', op)
        if branch:
            require(branch[1] in agreed, 'branch does not require the rank vote')
            break
        conjunction = re.fullmatch(r'(%\w+) = arith\.andi (%\w+), (%\w+) : i1', op)
        if conjunction and (conjunction[2] in agreed or conjunction[3] in agreed):
            agreed.add(conjunction[1])
        require('{' not in op and '}' not in op, 'unexpected region before guard')
    else:
        raise ValueError('missing guarded branch')
    arm, sep, rest = mid[pos:].partition('\n' + indent + '} else {')
    fallback = rest.partition('\n' + indent + '}')[0]
    require(sep and 'memref.store' in fallback and 'omp.parallel' not in fallback
            and 'mpi.send(' not in fallback, 'missing or parallelized ordered fallback')
    return arm


# The targeted traffic regression imports this stricter check with fast_arm.
def check_time_loop(arm, ranks, static, threaded=True):
    loop = re.search(r'^( +)scf.for [^\n]*\{\n(.*?)^\1\}', arm, re.M | re.S)
    worker = 'omp.parallel' if threaded else 'scf.for'
    require(loop and worker in loop[2] and 'dhir.local_cpu_region' in loop[2],
            'missing distributed timestep loop')
    body = loop[2]
    # Dynamic cuts have a whole-buffer fallback only in the else arm of a
    # chunk-depth check. Inspect the sufficiently wide path independently.
    if not static:
        pattern = r'^( +)scf.if %\w+ \{\n(.*?)^\1\} else \{\n(.*?)^\1\}'
        def wide(match):
            if 'mpi.send(' in match[2] and 'call @dhir_comm_bcast(' in match[3]:
                return match[2]
            return match[0]
        body = re.sub(pattern, wide, body, flags=re.M | re.S)
    require(not re.search(r'call @dhir_comm_(?:allgather|gather|bcast)|dhir\.(?:allgatherv|bcast)\(', body),
            'whole-grid collective on wide timestep path')
    faces = 2 * (ranks - 1) * (1 if static else 2)
    require(body.count('mpi.send(') == faces and body.count('mpi.recv(') == faces,
            'unexpected per-step face transfers')
    if ranks > 1:
        require(body.index('mpi.send(') < body.index(worker) and
                arm[loop.end():].count('mpi.send(') >= 2 * (ranks - 1), 'halo or exit placement')


def operands(header, op):
    operands = re.search(rf'"dhir\.{op}"\(([^)]+)\)', header)
    sizes = re.search(r'operandSegmentSizes = array<i32: ([\d, ]+)>', header)
    require(operands and sizes, f'missing {op} operands or segment sizes')
    args = operands[1].split(', ')
    segments = list(map(int, sizes[1].split(',')))
    require(sum(segments) == len(args) and all(arg.startswith('%') for arg in args),
            f'inconsistent {op} operand segments')
    return args, segments


def destinations(values):
    # Entry arguments keep their positions. Local SSA names can change
    # when placement introduces new slices and temporaries.
    return [value if value.startswith('%arg') else 'local' for value in values]


def integer(pattern, text, label):
    match = re.search(pattern, text)
    require(match, f'missing {label}')
    return int(match[1])


def check_guards(sel, tasks, mid):
    # Placement may add guards. Each guarded branch needs a rank vote
    # and a separate ordered arm, even on a one-rank configuration.
    guards = 0
    for marker in ('"dhir.if_disjoint"', '"dhir.all_disjoint"'):
        count = tasks.count(marker)
        require(count >= sel.count(marker), f'lost {marker} guard')
        guards += count
    for text, op in [(sel, 'replicate'), (tasks, 'task')]:
        if '"dhir.if_disjoint"' in text:
            _, sep, fallback = text.partition('\n    }, {')
            require(sep and f'"dhir.{op}"' not in fallback and 'memref.store' in fallback,
                    'missing or distributed entry fallback')
    votes = list(re.finditer(r'^ +mpi\.allreduce\(.*MPI_MIN,', mid, re.M))
    require(len(votes) >= guards, 'missing dominating rank vote')
    for vote in votes[:guards]:
        require('dhir.local_cpu_region' in fast_arm(mid[vote.start():]), 'inactive fast arm')
    return guards


def check(ranks, sel, tasks, mid, ll):
    selected = list(regions(sel, 'replicate'))
    placed = list(regions(tasks, 'task'))
    require(len(selected) == sel.count('"dhir.replicate"'), 'unparsed replicate region')
    require(len(placed) == tasks.count('"dhir.task"'), 'unparsed task region')

    outputs = {}
    axes = set()
    missing = set()
    for header, _, attrs in selected:
        rid = integer(r'replicateID = (\d+)', attrs, 'replicate ID')
        require(rid not in outputs, f'duplicate replicate ID {rid}')
        args, (reads, writes) = operands(header, 'replicate')
        require(writes > 0, f'replicate {rid} has no outputs')
        outputs[rid] = destinations(args[reads:])
        require('dhir.infer_delivery' in attrs and 'dhir.cpu_shard' not in attrs,
                f'replicate {rid} lacks the current delivery contract')
        if 'dhir.partition_axes' in attrs:
            require('dhir.node_zero' not in attrs, f'conflicting placement for replicate {rid}')
            axes.add(rid)
        owners = 1 if 'dhir.node_zero' in attrs else ranks
        missing.update((rid, node) for node in range(owners))

    parallel = 0
    for header, body, attrs in placed:
        rid = integer(r'repId = (\d+)', attrs, 'task replicate ID')
        node = integer(r'"node_id" = "node(\d+)"', header, 'task owner')
        require((rid, node) in missing, f'unexpected or duplicate owner {node} for replicate {rid}')
        missing.remove((rid, node))
        # Tasks can work on slices. Their actualBuffer segment names the
        # original destinations in the order selected by the replicate.
        args, (reads, writes, bases, bounds) = operands(header, 'task')
        start = reads + writes
        require(bounds in (0, 2) and writes == bases and
                destinations(args[start:start + bases]) == outputs[rid],
                f'task outputs differ from replicate {rid}')
        require(('shardGroup =' in header) == ('outputPartitionDims =' in header)
                == (rid in axes), f'task geometry differs from replicate {rid}')
        require('localOutputs =' in header and 'needBroadcast = true' not in header,
                'generated task acquired a premature publication obligation')
        parallel += 'scf.parallel' in body
    require(not missing, f'missing owners (replicate, node): {sorted(missing)}')

    # Worker granularity is a cost decision. Check that the chosen workers
    # survive through OpenMP and LLVM, including the fully serial case.
    fork = bool(re.search(r'call .*@__kmpc_fork_call\(', ll))
    barrier = bool(re.search(r'call .*@MPI_Barrier\(', ll))
    require(bool(parallel) == ('omp.parallel' in mid) == fork, 'inconsistent worker lowering')
    require(bool(placed) == ('mpi.barrier(' in mid) == barrier, 'inconsistent schedule barrier')
    if not selected:
        require('scf.for' in mid and 'memref.store' in mid, 'missing ordered computation')
        require('dhir.local_cpu_region' not in mid and 'mpi.send(' not in mid and 'mpi.recv(' not in mid,
                'unexpected distributed work')
    else:
        require(mid.count('dhir.local_cpu_region') >= len(placed), 'missing local CPU work')
        if ranks == 1:
            require('mpi.send(' not in mid and 'mpi.recv(' not in mid,
                    'unexpected single-owner exchange')
        elif len(placed) > len(selected):
            require(re.search(r'call .*@(MPI_Send|dhir_comm_)', ll), 'missing LLVM exchange')

    guards = check_guards(sel, tasks, mid)
    return dict(replicates=len(selected), outputs=' '.join(','.join(v) for v in outputs.values()),
                node_zero=sel.count('dhir.node_zero'), axis_partitions=len(axes),
                tasks=len(placed), parallel_tasks=parallel, guards=guards,
                private_histograms=tasks.count('dhir.local_histogram_private'),
                stencil_tasks=tasks.count('stencilPartitionDim'), sends=mid.count('mpi.send('),
                gathers=mid.count('call @dhir_comm_gather('), broadcasts=mid.count('call @dhir_comm_bcast('))


def compile_stages(compiler, src, ranks, dest):
    cmd = [compiler, src, ROOT / f'tests/configs/system_config_{ranks}_cpu.json']
    traces = ['--print-ownership', '--print-affine-band-decisions', '--print-local-workshare-decisions']
    for label, flags in [('task', STAGES[:3]), ('mid', STAGES[:5] + traces)]:
        with (dest / f'{label}.log').open('w') as log:
            subprocess.run([*cmd, *flags, '-o', dest / f'{label}.mlir'], check=True,
                           timeout=120, stderr=log, cwd=ROOT)


def report(rows, warnings, errors):
    print('## CPU plan checks\n')
    print(f'Checked {len(rows) + len(errors)} CPU plans. {len(errors)} failed. '
          'Optimization counts and distribution warnings are informational.\n')
    print('| Ranks | Valid plans | Ordered | Replicates | Node 0 only | Tasks | Parallel tasks | Workshares | SCC splits | Warnings |')
    print('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for ranks in RANKS:
        plans = [row for row in rows if row['ranks'] == ranks]
        ordered = sum(row['replicates'] == 0 for row in plans)
        columns = ('replicates', 'node_zero', 'tasks', 'parallel_tasks', 'workshares', 'scc_splits', 'fallback_warnings')
        totals = [sum(row[key] for row in plans) for key in columns]
        print('| ' + ' | '.join(map(str, [ranks, len(plans), ordered, *totals])) + ' |')
    print('\nSee `cpu-plans.csv` in the backend artifact for per-kernel decisions. '
          'Spaces separate regions in the outputs column.')
    if errors:
        print('\n### Failed checks\n')
        for error in errors:
            print(f'- {error}')
    if warnings:
        print(f'\n### Distribution fallbacks ({len(warnings)} distinct diagnostics)\n')
        for line, ranks in warnings.items():
            print(f'- P={",".join(map(str, sorted(ranks)))} `{line}`')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('translation', type=Path, help='output of check_lowering.py')
    dest_root = parser.parse_args().translation.resolve()
    compiler = subprocess.check_output(
        ['bash', '-ec', 'source tests/tools/env.sh; echo "$DHIR_OPT"'], text=True, cwd=ROOT).strip()
    rows, errors = [], []
    warnings = defaultdict(set)
    for suite, src in verified_corpus():
        for ranks in RANKS:
            dest = dest_root / f'{suite}_{src.stem}_{ranks}'
            try:
                compile_stages(compiler, src, ranks, dest)
                # Each stage reruns selection. Count diagnostics from one invocation only.
                log = (dest / 'mid.log').read_text()
                fallback = [line for line in log.splitlines() if 'warning: DHIR distribution fallback' in line]
                for line in fallback:
                    warnings[line.removeprefix(f'{ROOT}/')].add(ranks)
                plan = check(ranks, *((dest / f).read_text() for f in
                             ('selected.mlir', 'task.mlir', 'mid.mlir', 'kernel.ll')))
                rows.append(dict(suite=suite, kernel=src.stem, ranks=ranks, **plan,
                                 workshares=log.count('[local-workshare] accepted'),
                                 scc_splits=log.count('[scc-distribute] separated'),
                                 fissions=log.count('Distributed an output-owned loop nest'),
                                 interchanges=log.count('Interchanged affine band'),
                                 retained=log.count('action=retain'), deferred=log.count('action=defer'),
                                 resident=log.count('[residency] checked'), fallback_warnings=len(fallback)))
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                errors.append(f'{dest.name}: {error}')

    if rows:
        with (dest_root / 'cpu-plans.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    report(rows, warnings, errors)
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
