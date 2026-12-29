#!/usr/bin/env python3
"""Check the pinned CPU corpus through selection, placement, MPI and LLVM."""
import argparse
from pathlib import Path
import re
import subprocess

from check_lowering import ROOT, STAGES
from kernels import verified_corpus

# In source order, each space-delimited group names the output arguments
# (zero-based) of one selected region. L denotes a local allocation.
OUTPUTS = {
    "polybench": {
        "2mm": "6 10", "3mm": "5 8 11", "add2d": "4", "atax": "5 4",
        "bicg": "4 3 4", "doitgen": "5,3", "gemm": "5", "gemver": "3 9 9 8",
        "gesummv": "5,7", "jacobi": "3 2", "jacobi2d": "3 2", "mvt": "1 2",
        "stream6": "8", "symm": "4", "syr2k": "4 4", "syrk": "4",
        "floyd_warshall": "", "seidel": "", "trisolv": "", "trmm": "",
    },
    "rodinia": {
        # The checked SCF plans already selected fewer regions at 88ca011.
        # Heartwall, kmeans and myocyte stay ordered. Particlefilter, srad
        # and streamcluster retain 4, 2 and 4 regions (formerly 6, 3 and 9).
        "b_plus_tree": "9,8,10", "backprop": "4 5 7 8 11,12 9,10",
        "cfd": "4 6 7 5", "dwt2d": "6", "gaussian": "1 2 3",
        "hotspot": "5 4 5 5", "hotspot3D": "6 5 6", "hybridsort": "4,5",
        "lavaMD": "7", "leukocyte": "10", "lud": "1 1", "nn": "7,6",
        "particlefilter": "8,9,10 12,11 15,16 9,10,11", "pathfinder": "3 4 3 4,3",
        "srad": "8 8", "streamcluster": "L 7,6 8 8",
        "bfs": "", "heartwall": "", "huffman": "", "kmeans": "",
        "mummergpu": "", "myocyte": "", "nw": "",
    },
    "parboil": {
        "bfs": "4,5", "histo": "6", "mri_q": "2 8,9", "sad": "6",
        "sgemm": "7", "stencil": "5 4", "tpacf": "6,7,8 6 7,8",
        "cutcp": "", "lbm": "", "mri_gridding": "", "spmv": "",
    },
}
WORKSHARE = set("2mm 3mm add2d doitgen gemm gemver jacobi2d syr2k backprop cfd dwt2d "
                "hotspot hotspot3D leukocyte srad histo sgemm stencil".split())
STENCILS = {"jacobi", "jacobi2d", "pathfinder", "hotspot", "hotspot3D", "stencil"}
SCC = {"streamcluster": 1}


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


def check_product_chain(arm, log, ranks):
    # Follow the pointer of each broadcast back to an initialized private
    # allocation. Counting copies alone could hide a refresh of the product.
    copies, pointers, sent = {}, {}, []
    for line in arm.splitlines():
        if match := re.search(r'memref\.copy (%arg\d+), (%alloc\w*) :', line):
            copies[match[2]] = match[1]
        if match := re.search(r'(%\w+) = (?:memref\.extract_aligned_pointer_as_index|'
                              r'arith\.index_cast|llvm\.inttoptr) (%\w+) ', line):
            pointers[match[1]] = pointers.get(match[2], match[2])
        if match := re.search(r'call @dhir_comm_bcast\((%\w+),', line):
            source = copies.get(pointers.get(match[1]))
            require(source in {'%arg7', '%arg8', '%arg9', '%arg10'},
                    'product-chain broadcast is not a private input snapshot')
            sent.append(source)
    expected = ['%arg10', '%arg7', '%arg8', '%arg9'] if ranks > 1 else []
    require(sorted(sent) == expected, 'missing or repeated product-chain input')
    require(log.count('placement=inline action=gather') == 2 * ranks and
            all(len(re.findall(rf'version={v} .*placement=inline action=gather', log)) == ranks
                for v in (1, 2)) and
            arm.count('call @dhir_comm_gather(') == (2 if ranks > 1 else 0) and
            'mpi.send(' not in arm and 'mpi.recv(' not in arm and
            'dhir_comm_allgather' not in arm, 'product-chain visibility')


def check(suite, name, ranks, sel, tasks, mid, log, ll, forced=False):
    expected = OUTPUTS[suite][name].split()
    selected = list(regions(sel, 'replicate'))
    placed = list(regions(tasks, 'task'))
    require(len(selected) == sel.count('"dhir.replicate"'), 'unparsed replicate region')
    require(len(selected) == len(expected),
            f'expected {len(expected)} selected regions, saw {len(selected)}')
    require(len(placed) == len(expected) * ranks == tasks.count('"dhir.task"'), 'task coverage')
    require(log.count('[scc-distribute] separated') == SCC.get(name, 0), 'SCC split')
    if not expected:
        require('scf.for' in mid and 'memref.store' in mid, 'missing ordered computation')
        require('omp.parallel' not in mid and 'mpi.barrier(' not in mid and
                '@__kmpc_fork_call(' not in ll, 'unexpected distributed work')
        return
    ids = set()
    expected_axes = {}
    for (header, _, attrs), outputs in zip(selected, expected):
        start, count = map(int, re.search(r'array<i32: (\d+), (\d+)>', header).groups())
        args = header.split('"dhir.replicate"(')[1].split(')')[0].split(', ')
        actual = ['L' if v.startswith('%alloc') else v.removeprefix('%arg') for v in args[start:]]
        require(len(actual) == count and ','.join(actual) == outputs, f'expected {outputs}, saw {actual}')
        rid = int(re.search(r'replicateID = (\d+)', attrs)[1])
        require('dhir.infer_delivery' in attrs and 'dhir.cpu_shard' not in attrs,
                'generated placement lacks the current delivery contract')
        expected_axes[rid] = 'dhir.partition_axes' in attrs
        ids.add(rid)
    require(len(ids) == len(expected), 'duplicate replicate ID')
    # These small bands fall below the default worker threshold. Recheck
    # both the cost decision and the independent parallel recipe below.
    small = set() if forced else {'jacobi': {1, 2}, 'gemver': {3}, 'bicg': {1}}.get(name, set())
    owners = set()
    for header, body, attrs in placed:
        rid = int(re.search(r'repId = (\d+)', attrs)[1])
        node = int(re.search(r'"node_id" = "node(\d+)"', header)[1])
        owners.add((rid, node))
        require(('shardGroup =' in header) == ('outputPartitionDims =' in header)
                == expected_axes[rid], 'task geometry differs from the selected recipe')
        require('localOutputs =' in header and 'needBroadcast = true' not in header,
                'generated task acquired a premature publication obligation')
        require(('scf.parallel' in body) == (rid not in small), 'local task threshold')
    require(owners == {(rid, node) for rid in ids for node in range(ranks)}, 'missing owner')
    threaded = bool(ids - small)
    require('mpi.barrier(' in mid and mid.count('dhir.local_cpu_region') >= len(placed)
            and ('omp.parallel' in mid) == threaded and
            bool(re.search(r'call .*@__kmpc_fork_call\(', ll)) == threaded, 'worker lowering')
    if ranks > 1:
        require(re.search(r'call .*@(MPI_Send|dhir_comm_)', ll), 'missing LLVM exchange')
    # A single owner reading and writing only its one output has no
    # descriptor pair to vote on. A supplied guard must still survive.
    single_buffer = (ranks == 1 and len(selected) == 1 and
                     'array<i32: 0, 1>' in selected[0][0] and
                     'array<i32: 0, 1, 1, 2>' in placed[0][0] and
                     'dhir.if_disjoint' not in tasks and 'dhir.all_disjoint' not in tasks)
    if single_buffer:
        arm = mid
        require('mpi.send(' not in mid and 'mpi.recv(' not in mid,
                'unexpected single-owner exchange')
    elif name != 'lud':
        arm = fast_arm(mid)
        require('dhir.local_cpu_region' in arm and ('omp.parallel' in arm) == threaded, 'inactive fast arm')
    if '"dhir.if_disjoint"' in sel:
        for text, op in [(sel, 'replicate'), (tasks, 'task')]:
            _, sep, fallback = text.partition('\n    }, {')
            require(sep and f'"dhir.{op}"' not in fallback and 'memref.store' in fallback,
                    'entry fallback changed')
    require(('[local-workshare] accepted' in log) == (name in WORKSHARE), 'local worksharing')
    require(log.count('Distributed an output-owned loop nest') ==
            {'gaussian': 1, 'atax': 1, 'bicg': 2}.get(name, 0), 'output fission')
    if name in ('atax', 'bicg', 'mri_q'):
        require('Interchanged affine band' in log, 'interchange')
    if name in ('tpacf', 'hybridsort'):
        require(tasks.count('dhir.local_histogram_private') == ranks * (3 if name == 'tpacf' else 1)
                and 'partialReduceKinds = ["addi"' in tasks and 'arith.addi' in arm,
                'private histogram or exact combine')
    if name in ('cfd', 'particlefilter'):
        require('-> RetainOwnedShard' in log and
                re.search(r'proposed=RetainOwnedShard .*action=(defer|retain)', log),
                'ownership retention')
    if name in STENCILS:
        require('stencilPartitionDim' in tasks and '[residency] checked' in log and
                log.count('placement=exit') >= 2 * ranks, 'resident plan')
        check_time_loop(arm, ranks, name.startswith('jacobi'), threaded)
    if name == '2mm':
        check_product_chain(arm, log, ranks)
    if name == 'hotspot':
        require(re.search(r'version=4 .*placement=inline action=gather', log), 'terminal copy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('translation', type=Path, help='output of check_lowering.py')
    args = parser.parse_args()
    compiler, abi, translate = subprocess.check_output(
        ['bash', '-ec', 'source tests/tools/env.sh; echo "$DHIR_OPT"; echo "$DHIR_MPI_IMPL"; echo "$MLIR_TRANSLATE"'],
        text=True, cwd=ROOT).splitlines()
    checked = 0
    mismatches = []
    for suite, src in verified_corpus():
        for ranks in (1, 2, 4):
            dest = args.translation / f'{suite}_{src.stem}_{ranks}'
            cmd = [compiler, src, ROOT / f'tests/configs/system_config_{ranks}_cpu.json']
            for label, flags in [('task', STAGES[:3]), ('mid', STAGES[:5] + [
                    '--print-ownership', '--print-affine-band-decisions', '--print-local-workshare-decisions'])]:
                with (dest / (label + '.log')).open('w') as log:
                    subprocess.run([*cmd, *flags, '-o', dest / (label + '.mlir')], check=True,
                                   timeout=120, stderr=log, cwd=ROOT)
            try:
                check(suite, src.stem, ranks, *((dest / f).read_text() for f in
                      ('selected.mlir', 'task.mlir', 'mid.mlir', 'mid.log', 'kernel.ll')))
                if src.stem in ('gemver', 'jacobi'):
                    def force(flags):
                        return subprocess.run([*cmd, *flags, '--task-parallel-min-work=0',
                                               '--print-ownership', '--print-local-workshare-decisions'],
                                              capture_output=True, text=True, check=True, timeout=120, cwd=ROOT)
                    forced = force(STAGES[:5])
                    llvm = subprocess.run([translate, '--mlir-to-llvmir'],
                                          input=force([*STAGES, f'--mpi-impl={abi}']).stdout,
                                          capture_output=True, text=True, check=True, timeout=120)
                    check(suite, src.stem, ranks, (dest / 'selected.mlir').read_text(),
                          force(STAGES[:3]).stdout, forced.stdout, forced.stderr,
                          llvm.stdout, forced=True)
            except Exception as error:
                mismatches.append(f"{dest.name}: {error}")
            checked += 1
    require(checked == 162, 'incomplete corpus')
    print(f'Checked {checked} CPU plans, {len(mismatches)} mismatches')
    if mismatches:
        raise SystemExit('\n'.join(mismatches))


if __name__ == '__main__':
    main()
