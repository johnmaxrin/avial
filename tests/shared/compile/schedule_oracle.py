"""Bounded, independent replay of the IR emitted for two small kernels.

Each rank runs up to the next blocking operation, then both operations have
to match. Never execute a mutated schedule under MPI. Interpret just the
1-D integer subset used here and fail on new operations in the payload.
"""
import operator
import re
import subprocess
import sys
from dataclasses import dataclass
from itertools import product, zip_longest


compiler, cpu_config, gpu_config = sys.argv[1:]


def compile_ir(source, *args, reject=None):
    p = subprocess.run([compiler, '-', *args], input=source, capture_output=True,
                       text=True, timeout=30)
    if reject:
        if p.returncode <= 0 or not re.search('error: .*' + reject, p.stderr):
            raise RuntimeError(f'expected {reject}, exit {p.returncode}\n{p.stderr[:1000]}')
    elif p.returncode:
        raise RuntimeError(p.stderr[:1000])
    return p.stdout, p.stderr


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def reject(reason, check, original, mutated):
    require(original != mutated, 'mutation did not apply')
    try:
        check(mutated)
    except ValueError as error:
        if str(error) != reason:
            raise
        return
    raise RuntimeError(f'accepted mutation, expected {reason}')


@dataclass
class View:
    cells: list
    addresses: range
    device: bool = False

    @classmethod
    def buffer(cls, values, device=False):
        return cls(values, range(len(values)), device)

    def at(self, index):
        require(0 <= index < len(self.addresses), 'out of bounds')
        require(self.cells, 'use after free')
        return self.addresses[index]

    def read(self, i):
        value = self.cells[self.at(i)]
        require(value is not None, 'uninitialized read')
        return value

    def copy_from(self, source):
        require(len(self.addresses) == len(source.addresses), 'count mismatch')
        for i in range(len(self.addresses)):
            self.cells[self.at(i)] = source.read(i)


@dataclass
class Slot:
    host: View
    access: int
    previous: int = -1
    retain: bool = False
    discharge: bool = False
    device: View = None


class Device:
    """Replay the exact-tile contract with no optional runtime cache.

    Only the two full, dense kernels below are supported. A device pointer is
    obtained through the emitted ABI, independently of the ownership trace.
    """
    def __init__(self, bits):
        self.width = bits // 8
        self.slots = []
        self.retained = {}
        self.allocations = self.uploads = self.downloads = self.completed = 0
        self.discarded = set()
        self.synced = False

    def task_uses(self, base, capacity, host, count, access):
        require(not self.synced and not any(s.device for s in self.slots), 'task order')
        require(base.cells is host.cells and base.addresses == host.addresses and
                capacity == count == self.width * len(host.addresses), 'device span')
        require(not host.device and access in (1, 6), 'device access')
        self.slots.append(Slot(host, access))

    def task_link(self, previous, retain, discharge):
        require(self.slots and previous >= -1 and retain in (0, 1) and
                discharge in (0, 1), 'device link')
        slot = self.slots[-1]
        require(not slot.device and (not discharge or (retain and slot.access == 6)),
                'device discharge')
        slot.previous, slot.retain, slot.discharge = previous, retain, discharge

    def acquire(self, index):
        require(0 <= index < len(self.slots), 'device slot')
        slot = self.slots[index]
        require(not slot.device, 'duplicate acquire')
        if slot.previous >= 0:
            old = self.retained.pop(slot.previous, None)
            require(old and old.host.cells is slot.host.cells and
                    old.host.addresses == slot.host.addresses, 'wrong retained tile')
            slot.device = old.device
        else:
            slot.device = View.buffer([None] * len(slot.host.addresses), True)
            self.allocations += 1
            if slot.access == 1:
                slot.device.copy_from(slot.host)
                self.uploads += 1
        return slot.device

    def task_done(self):
        require(not self.retained and len(self.slots) == 3 and
                all(slot.device for slot in self.slots), 'device lifetime')
        for i, slot in enumerate(self.slots):
            if slot.access == 6 and not slot.discharge:
                slot.host.copy_from(slot.device)
                self.downloads += 1
            if not slot.retain:
                slot.device.cells.clear()
            else:
                self.retained[i] = slot
        self.slots.clear()
        self.completed += 1

    def discard(self, host, count):
        require(count == self.width * len(host.addresses) and
                all(slot.host.cells is not host.cells for slot in self.retained.values()),
                'early discard')
        self.discarded.add(id(host.cells))

    def sync_host(self):
        require(not self.slots and not self.retained and self.completed == 2, 'device lifetime')
        require((self.allocations, self.uploads, self.downloads) == (4, 2, 1), 'device copies')
        self.synced = True


def region(lines):
    """Split structured control recursively, preserving SSA names and both arms."""
    ops = []
    for line in lines:
        if line.startswith('}') or line == 'return':
            return ops, line == '} else {'
        body, other = [], []
        if line.endswith('{'):
            body, has_else = region(lines)
            if has_else:
                other, _ = region(lines)
        ops.append((line, body, other))
    raise ValueError('unterminated scope')


def program(ir):
    # Supply the two maps by their ABI positions. Follow the casts to the
    # actual buffers so the emitted loads still determine rank and peer.
    before, after = ir.split('call @buildRankNodeMaps(')
    names = re.findall(r'%[\w-]+', after.split(')', 1)[0])[1:]
    for op in ('llvm.inttoptr', 'arith.index_cast', 'memref.extract_aligned_pointer_as_index'):
        defs = dict(re.findall(r'(%[\w-]+) = ' + re.escape(op) + r' (%[\w-]+)', before))
        names = [defs[name] for name in names]
    rank = re.search(r'(%\w+) = mpi.comm_rank', before)[1]
    code, _ = region(iter(line.strip() for line in after.splitlines()[1:] if line.strip()))
    return (rank, *names), code


def run(code, env, bits, live, gpu, on_device=False):
    """Yield blocking calls to the protocol checker. All other work is local."""
    for line, body, other in code:
        result, _, rhs = line.partition(' = ') if line.startswith('%') else ('', '', line)
        op = rhs.split()[0].split('(')[0]
        names = re.findall(r'%[\w-]+', rhs)
        if op in ('scf.for', 'scf.parallel'):
            iv, lower, upper, step = names
            for i in range(env[lower], env[upper], env[step]):
                yield from run(body, {**env, iv: i}, bits, live, gpu, on_device or op == 'scf.parallel')
            continue
        if op == 'scf.if':
            chosen = body if env[names[0]] else other
            env[result] = yield from run(chosen, env.copy(), bits, live, gpu, on_device)
            continue
        if op == 'scf.yield':
            return env[names[0]]
        if op == 'scf.reduce':
            continue
        if op == 'mpi.barrier':
            require(not gpu.completed or gpu.synced, 'missing wait')
            yield ('barrier',)
            continue
        if op in ('mpi.send', 'mpi.recv'):
            yield (op, *(env[name] for name in names[:3]))
            continue
        args = [env[name] for name in names]
        if op in ('call', 'func.call') and '@dhir_comm_bcast(' in rhs:
            yield ('broadcast', *args)
        elif op in ('call', 'func.call') and '@dhir_gpu_' in rhs:
            name = rhs.split('@dhir_gpu_')[1].split('(')[0]
            require(name in ('task_uses', 'task_link', 'acquire', 'task_done', 'discard',
                             'sync_host'), 'unsupported runtime call')
            env[result] = getattr(gpu, name)(*args)
        elif op in ('llvm.mlir.undef', 'llvm.mlir.poison'):
            env[result] = {}
        elif op == 'llvm.mlir.constant':
            env[result] = int(re.search(r'constant\((-?\d+)', rhs)[1])
        elif op == 'llvm.insertvalue':
            value, descriptor = args
            index = int(re.search(r'\[(\d+)\]', rhs)[1])
            env[result] = {**descriptor, index: value}
        elif op == 'builtin.unrealized_conversion_cast':
            desc, = args
            require('dhir.device_memory' in rhs and desc[0] is desc[1] and
                    desc[1].device and desc[2] == 0, 'device descriptor')
            env[result] = desc[1]
        elif op == 'memref.reinterpret_cast':
            buf, = args
            require(buf.device and f'offset: [0], sizes: [{len(buf.addresses)}], strides: [1]' in rhs,
                    'device layout')
            env[result] = buf
        elif op == 'arith.constant':
            literal = rhs.split()[1]
            env[result] = True if literal == 'true' else int(literal)
        elif op in ('arith.index_cast', 'llvm.inttoptr', 'memref.extract_aligned_pointer_as_index'):
            env[result] = args[0]
        elif op == 'arith.cmpi':
            pred = rhs.split()[1].rstrip(',')
            env[result] = {'eq': operator.eq, 'slt': operator.lt, 'ult': operator.lt}[pred](*args)
        elif op in ('arith.addi', 'arith.subi', 'arith.muli', 'arith.andi'):
            value = {'arith.addi': operator.add, 'arith.subi': operator.sub,
                     'arith.muli': operator.mul, 'arith.andi': operator.and_}[op](*args)
            env[result] = value % (1 << bits) if rhs.endswith(f': i{bits}') else value
        elif op == 'memref.alloc':
            extent = int(re.search(r'memref<(\d+)x', rhs)[1])
            buf = View.buffer([None] * extent)
            env[result] = buf
            live.add(id(buf.cells))
        elif op == 'memref.dealloc':
            buf, = args
            require(id(buf.cells) in live and not buf.device, 'invalid free')
            require(not gpu.completed or id(buf.cells) in gpu.discarded, 'missing discard')
            live.remove(id(buf.cells))
            buf.cells.clear()
        elif op == 'memref.subview':
            base = args[0]
            off, size, stride = (env[x] if x.startswith('%') else int(x)
                                 for x in re.findall(r'\[([^\]]+)\]', rhs.split(' : ')[0]))
            base.at(off + stride * (size - 1))
            env[result] = View(base.cells, base.addresses[off:off+size*stride:stride], base.device)
        elif op == 'memref.copy':
            src, dst = args
            require(not (dst.device or src.device), 'copy space')
            dst.copy_from(src)
        elif op == 'memref.load':
            buf, i = args
            require(buf.device == on_device, 'load space')
            env[result] = buf.read(i)
        elif op == 'memref.store':
            value, buf, i = args
            require(buf.device == on_device, 'store space')
            buf.cells[buf.at(i)] = value
        else:
            raise ValueError(f'unsupported operation {line}')


def rank_program(ir, order, rank, arguments, bits):
    (rank_id, rank_to_node, node_to_rank), code = program(ir)
    env = {rank_id: rank, rank_to_node: View.buffer(list(order)),
           node_to_rank: View.buffer([order.index(n) for n in range(len(order))])}
    env.update({f'%arg{i}': value for i, value in enumerate(arguments)})
    live = set()
    gpu = Device(bits)
    yield from run(code, env, bits, live, gpu)
    require(not live, 'unreleased buffer')


def stencil(n, bits):
    ty = f'memref<{n}xi{bits}>'
    return f'''func.func @stencil(%a: {ty}, %steps: index, %flag: i1) {{
  %b = memref.alloc() : {ty}
  memref.copy %a, %b : {ty} to {ty}
  %bias = scf.if %flag -> (i{bits}) {{
    %c2 = arith.constant 2 : i{bits}
    scf.yield %c2 : i{bits}
  }} else {{
    %c7 = arith.constant 7 : i{bits}
    scf.yield %c7 : i{bits}
  }}
  affine.for %t = 0 to %steps {{
    affine.for %i = 1 to {n-1} {{
      %l = affine.load %a[%i - 1] : {ty}
      %r = affine.load %a[%i + 1] : {ty}
      %x = arith.addi %l, %r : i{bits}
      %v = arith.addi %x, %bias : i{bits}
      affine.store %v, %b[%i] : {ty}
    }}
    affine.for %i = 1 to {n-1} {{
      %x = affine.load %b[%i] : {ty}
      affine.store %x, %a[%i] : {ty}
    }}
  }}
  memref.dealloc %b : {ty}
  return
}}'''


def check_stencil(ir, n, bits, order, steps, flag, observe_exit=(True, True)):
    # A unit marker requests both publications. The per-field contract is in
    # source write order (scratch, caller), independent of emitted MPI sites.
    publish_scratch, publish_caller = observe_exit
    mask = (1 << bits) - 1
    initial = [[(123 + 41*i + 53*node) & mask for i in range(n)] for node in order]
    fields = [View.buffer(values.copy()) for values in initial]
    root = order.index(0)
    # Independent ordered solution, including the exact version required by
    # each halo exchange. The root supplies the input only on the taken path.
    states = [initial[root]]
    for _ in range(steps):
        old = states[-1]
        nxt = old.copy()
        for i in range(1, n-1):
            nxt[i] = (old[i-1] + old[i+1] + (2 if flag else 7)) & mask
        states.append(nxt)
    cut = (n+1)//2
    expected = []
    if steps:
        expected.extend([('broadcast', 'scratch', 0), ('broadcast', 'caller', 0)])
        for t in range(steps):
            expected.extend([(0, 'caller', range(cut-1, cut), t),
                             (1, 'caller', range(cut, cut+1), t)])
        if publish_scratch:
            expected.extend([(1, 'scratch', range(cut, n-1), steps),
                             ('broadcast', 'scratch', steps)])
        expected.append((1, 'caller', range(cut, n-1), steps))
        if publish_caller:
            expected.append(('broadcast', 'caller', steps))
    expected.append('barrier')
    ranks = [rank_program(ir, order, rank, [a, steps, flag], bits)
             for rank, a in enumerate(fields)]
    for left, right, event in zip_longest(*ranks, expected):
        require(left and right and event, 'unmatched operation')
        if event == 'barrier':
            require(left == right == ('barrier',), 'missing barrier')
            continue
        slot = event[1]
        for rank, actual in enumerate((left, right)):
            if actual[0] != 'barrier':
                require((actual[1].cells is fields[rank].cells) == (slot == 'caller'),
                        'wrong field')
        if event[0] == 'broadcast':
            require(left[0] == right[0] == 'broadcast', 'missing publication')
            require(left[2:] == right[2:] == (bits//8, n, root), 'broadcast shape')
            pair = (left[1], right[1])
            require(pair[root].cells == states[event[2]], 'stale publication')
            pair[1-root].copy_from(pair[root])
        else:
            owner, _, addresses, version = event
            sender = order.index(owner)
            tx, rx = (left, right) if sender == 0 else (right, left)
            require(tx[0] == 'mpi.send' and rx[0] == 'mpi.recv', 'unmatched peer')
            require(tx[2] == rx[2] and (tx[3], rx[3]) == (1-sender, sender), 'peer or tag')
            require(tx[1].addresses == rx[1].addresses == addresses, 'wrong transmitted cells')
            for j, i in enumerate(addresses):
                require(tx[1].read(j) == states[version][i], 'stale send')
            rx[1].copy_from(tx[1])
    for rank, field in enumerate(fields):
        result = states[-1] if steps else initial[rank]
        if steps and rank != root and not publish_caller:
            # The peer owns the upper rows. Its lower halo is from the last
            # iteration's input and the other lower rows retain the root seed.
            result = states[0].copy()
            result[cut-1] = states[-2][cut-1]
            result[cut:n-1] = states[-1][cut:n-1]
        require(field.cells == result, 'wrong visible stencil')


def check_cpu(n, bits):
    tasks, _ = compile_ir(stencil(n, bits), cpu_config, '--affine-to-dhir', '--std-to-dhir',
                          '--distribute-min-work=0', '--lower-replicate', '--task-parallel-loops=false')
    flags = [cpu_config, '--lower-converge', '--dhir-to-mpi', '--debug-depgraph',
             '--print-ownership', '--dhir-comm-report']
    marker = 'dhir.observe_exit = array<i1: false, false>'
    require(tasks.count(marker) == 1, 'unexpected source exit contract')

    def verify_checkpoint(replacement, observation):
        ir, log = compile_ir(tasks.replace(marker, replacement), *flags)
        sites = re.findall(r'\[comm\] (\S+)', log)
        require(sites == re.findall(r'(dhir_comm_bcast|mpi\.(?:send|recv|barrier))\(',
                                    ir.split('call @buildRankNodeMaps(')[1]), 'communication trace')
        require(len(re.findall(r'\[halo-demand\].* left=1 right=1', log)) == 2, 'halo trace')
        for order, steps, flag in product(((0, 1), (1, 0)), (0, 1, 3), (False, True)):
            check_stencil(ir, n, bits, order, steps, flag, observation)
        return ir

    ir = verify_checkpoint(marker, (False, False))
    verify_checkpoint('dhir.observe_exit = array<i1: true, false>', (True, False))
    verify_checkpoint('dhir.observe_exit = array<i1: false, true>', (False, True))
    both = verify_checkpoint('dhir.observe_exit = array<i1: true, true>', (True, True))
    unit = verify_checkpoint('dhir.observe_exit', (True, True))
    require(unit == both, 'unit and all-true exit contracts disagree')
    if (n, bits) != (7, 32):
        return
    # These are malformed *inputs*. Require compiler diagnostics before MPI
    # conversion can succeed, independently of the test interpreter.
    for old, new, reason in [
        ('haloLeft = 1', 'haloLeft = 0', 'does not cover input'),
        ('outRanges = array<i64: 1, 4>', 'outRanges = array<i64: 1, 3>', 'region mismatch'),
        ('localOutputs = array<i64: 0>', 'localOutputs = array<i64: 1>', 'not the index'),
        ('repId = 1', 'repId = 9', 'matching shardGroup and repId'),
        (marker, 'dhir.observe_exit = array<i1: false>', 'one flag per destination'),
    ]:
        require(old in tasks, f'missing {old}')
        compile_ir(tasks.replace(old, new, -1 if old.startswith('halo') else 1), *flags, reject=reason)

    # Post-emission mutations go only to the offline protocol checker.
    def replay(mutant):
        check_stencil(mutant, n, bits, (1, 0), 3, True, (False, False))

    reject('wrong field', replay, ir, re.sub(r'^.*call @dhir_comm_bcast\(.*$', '', ir, 1, re.M))
    # A missing mandatory exit broadcast must still fail after all local
    # computations, halo exchanges and the final root gather succeeded.
    def replay_unit(mutant):
        check_stencil(mutant, n, bits, (1, 0), 3, True)

    last = unit.rindex('func.call @dhir_comm_bcast(')
    reject('missing publication', replay_unit, unit, unit[:last] + unit[unit.index('\n', last):])
    reject('unmatched peer', replay, ir, re.sub(r'^.*mpi.recv\(.*$', '', ir, 1, re.M))
    reject('wrong transmitted cells', replay, ir,
           re.sub(r'(memref.subview %arg0\[)%\w+(\] \[%)', r'\g<1>0\2', ir, 1))
    reject('stale send', replay, ir, ir.replace('arith.constant 2 : i32', 'arith.constant 8 : i32', 1))


def check_device(ir, n, bits):
    mask = (1 << bits) - 1
    a = [(79*i + 5) & mask for i in range(n)]
    b = [(27*i + 9) & mask for i in range(n)]
    result = [None] * n
    args = [View.buffer(x) for x in (a.copy(), b.copy(), result)]
    require(list(rank_program(ir, (0,), 0, args, bits)) == [('barrier',)], 'device completion')
    require(args[0].cells == a and args[1].cells == b, 'changed input')
    require(result == [((x+y)*y) & mask for x, y in zip(a, b)], 'wrong visible result')


def check_wait(llvm):
    # The wrappers return a common stream inside tasks. Each launch must
    # still signal that stream before task_done, and the runtime must drain
    # outstanding work before the schedule returns control to the caller.
    tasks = llvm.split('llvm.call @dhir_gpu_task_done()')
    require(len(tasks) == 3, 'device calls')
    for task in tasks[:2]:
        stream = re.search(r'(%\w+) = llvm.call @mgpuStreamCreate\(\)', task)
        launch = re.search(r'gpu.launch_func <(%\w+) :', task)
        require(stream and launch and stream[1] == launch[1] and
                task.index('llvm.call @dhir_gpu_acquire(') < stream.start() < launch.start(),
                'wrong stream')
        tail = task[launch.end():].split('llvm.call @mgpuStreamDestroy(')[0]
        require(f'llvm.call @mgpuStreamSynchronize({stream[1]})' in tail, 'missing wait')
    require('llvm.call @dhir_gpu_sync_host()' in tasks[-1].split('llvm.call @MPI_Barrier(')[0],
            'missing wait')


def check_gpu(n, bits):
    ty = f'memref<{n}xi{bits}>'
    source = f'''func.func @device(%a: {ty}, %b: {ty}, %out: {ty}) {{
      %tmp = memref.alloc() : {ty}
      linalg.add ins(%a, %b : {ty}, {ty}) outs(%tmp : {ty})
      linalg.mul ins(%tmp, %b : {ty}, {ty}) outs(%out : {ty})
      memref.dealloc %tmp : {ty}
      return
    }}'''
    stages = [gpu_config, '--linalg-to-dhir', '--std-to-dhir', '--distribute-min-work=0']
    tasks, _ = compile_ir(source, *stages)
    ir, log = compile_ir(tasks, '--convert-dhir-to-mpi=print-ownership comm-report', '--debug-depgraph')
    check_device(ir, n, bits)
    bindings = re.findall(r'upload=(\d) download=(\d).*? bytes=(\d+)', log)
    require(len(bindings) == 6 and all(int(size) == n*bits//8 for _, _, size in bindings), 'device extent')
    require(sum(int(up) for up, _, _ in bindings) == 2 and
            sum(int(down) for _, down, _ in bindings) == 1,
            'device copies')
    require(log.count('reuse-task=') == 2, 'device reuse')
    if (n, bits) != (7, 32):
        return

    def replay(mutant):
        check_device(mutant, n, bits)

    # Mark the input as a complete overwrite, losing its initial upload.
    uses = re.findall(r'call @dhir_gpu_task_uses\(([^)]+)\)', ir)
    require(len(uses) == 6, 'device operands')
    omit_input = uses[1].rsplit(', ', 1)[0] + ', ' + uses[0].rsplit(', ', 1)[1]
    reject('uninitialized read', replay, ir, ir.replace(uses[1], omit_input, 1))
    reject('device span', replay, ir, ir.replace('arith.constant 28 : i64',
                                                'arith.constant 24 : i64', 1))
    # A same-sized tile with a different host origin is not interchangeable.
    links = re.findall(r'call @dhir_gpu_task_link\(([^)]+)\)', ir)
    require(len(links) == 4, 'device links')
    wrong_slot = re.findall(r'call @dhir_gpu_acquire\(([^)]+)\)', ir)[2]
    bad_link = links[2].replace(links[2].split(', ')[0], wrong_slot, 1)
    reject('wrong retained tile', replay, ir, ir.replace(links[2], bad_link, 1))
    reject('task order', replay, ir, re.sub(r'^.*call @dhir_gpu_task_done.*$', '', ir, 1, re.M))
    reject('missing discard', replay, ir, re.sub(r'^.*call @dhir_gpu_discard.*$', '', ir, 1, re.M))
    reject('unreleased buffer', replay, ir, re.sub(r'^.*memref.dealloc.*$', '', ir, 1, re.M))
    reject('missing wait', replay, ir, re.sub(r'^.*call @dhir_gpu_sync_host.*$', '', ir, 1, re.M))
    reject('out of bounds', replay, ir, ir.replace('arith.cmpi ult', 'arith.cmpi eq', 1))
    # Redirect the final producer edge to the still-live second input, with
    # the same type and valid address, so a lifetime-only check would pass.
    loads = re.findall(r'memref.load (%\w+)\[.* : memref<7xi32>', ir)
    require(len(loads) == 4 and loads[2] != loads[3], 'device operands')
    reject('wrong visible result', replay, ir,
           ir.replace(f'memref.load {loads[2]}[', f'memref.load {loads[3]}[', 1))
    llvm, _ = compile_ir(source, *stages, '--mpi-impl=mpich', '--dhir-to-mpi',
                         '--lower-to-llvm', '--gpu-binary-format=isa')
    check_wait(llvm)
    reject('missing wait', check_wait, llvm,
           re.sub(r'^.*llvm.call @mgpuStreamSynchronize.*$', '', llvm, 1, re.M))


if __name__ == '__main__':
    for extent, width in product((6, 7, 10), (8, 32)):
        check_cpu(extent, width)
        check_gpu(extent, width)
