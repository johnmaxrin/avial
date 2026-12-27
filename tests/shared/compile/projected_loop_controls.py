"""Vary one fact of the mapped-producer, SCF-consumer fixture at a time."""
from pathlib import Path
import re
import subprocess
import sys


opt, topology, path = sys.argv[1:]
source = Path(path).read_text()
start = source.index('\nfunc.func @mapped_then_scf(')
kernel = source[start:source.index('\n}', start) + 2]


def lower(program, config=topology, expected_faces=None):
    cmd = [opt, '-', config, '--affine-to-dhir', '--linalg-to-dhir',
           '--distribute-min-work=0', '--std-to-dhir', '--lower-replicate']
    tasks = subprocess.check_output(cmd, text=True, input=program)
    result = subprocess.run([opt, '-', config, '--dhir-to-mpi', '--print-ownership'],
                            text=True, input=tasks, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    assert result.returncode == 0, result.stderr
    if expected_faces is not None:
        faces = re.findall(r'\[window\].* node=(.*)', result.stderr)
        assert faces == expected_faces, result.stderr
    return tasks, result.stdout


def exchanges(ir):
    sends = re.findall(r'mpi.send\(.*memref<1x8x[^x]+x66xf32', ir)
    recvs = re.findall(r'mpi.recv\(.*memref<1x8x[^x]+x66xf32', ir)
    assert len(sends) == len(recvs), (sends, recvs)
    return len(sends)


# Relate the trace to the exact input views and to the emitted handshakes.
# The same consumer can be an SCF fold or a structured indexing map.
prefix = kernel[:kernel.index('  %zero =')]
conv = source[source.index('  linalg.conv_2d_nchw_fchw'):]
mapped = prefix + conv[:conv.index('\n}') + 2]
faces = ['0 axis=2 owned=[0,33) left=0 right=1',
         '1 axis=2 owned=[33,66) left=1 right=0']
for program in (kernel, mapped):
    tasks, emitted = lower(program, expected_faces=faces)
    for start in (0, 32):
        assert f'[0, 0, {start}, 0] [1, 8, 34, 66]' in tasks
    assert exchanges(emitted) == 2 and 'call @dhir_comm_' not in emitted
    assert emitted.count('mpi.send(') == emitted.count('mpi.recv(') == 3

# Four senders each own four rows. A thirteen-row kernel needs rows from
# beyond the immediate neighbor. Gather all slabs, then refresh the field.
wide = kernel.replace('1x8x66x66', '1x8x16x66').replace('1x2x64x64', '1x2x4x64')
wide = wide.replace('2x8x3x3', '2x8x13x3').replace('  %c64 =', '''  %c13 = arith.constant 13 : index
  %c4 = arith.constant 4 : index
  %c64 =''')
wide = wide.replace('%h = %c0 to %c64', '%h = %c0 to %c4')
wide = wide.replace('%ky = %c0 to %c3', '%ky = %c0 to %c13')
tasks, emitted = lower(wide, str(Path(topology).with_name('system_config_4_cpu.json')), [])
assert tasks.count('"dhir.task"') == 8
assert exchanges(emitted) == 3
assert emitted.count('call @dhir_comm_bcast') == 1

# A batch split preserves complete spatial extents on each rank.
batched = kernel.replace('1x8x66x66', '2x8x66x66').replace('1x2x64x64', '2x2x64x64')
batched = batched.replace('%n = %c0 to %c1', '%n = %c0 to %c2')
tasks, emitted = lower(batched, expected_faces=[])
assert tasks.count('"dhir.task"') == 4
assert '[1, 0, 0, 0] [1, 8, 66, 66]' in tasks and '[1, 0, 0, 0] [1, 2, 64, 64]' in tasks
assert exchanges(emitted) == 0 and 'call @dhir_comm_allgather' not in emitted

# A copy to a caller-visible argument observes every row before the window.
observed = kernel.replace('%dst: memref', '%snapshot: memref<1x8x66x66xf32>, %dst: memref')
observed = observed.replace('  %zero =', '  memref.copy %tmp, %snapshot : memref<1x8x66x66xf32> to memref<1x8x66x66xf32>\n  %zero =')
tasks, emitted = lower(observed, expected_faces=[])
assert 'memref.copy' in tasks and exchanges(emitted) == 0
assert 'call @dhir_comm_allgather' in emitted or 'call @dhir_comm_bcast' in emitted

# A new allocation after release starts a fresh generation. Each new producer
# and its own consumer must exchange two faces, even at identical coordinates.
header, _ = kernel.split('  %tmp = memref.alloc()', 1)
header = header.replace('%dst: memref', '%second: memref<1x2x64x64xf32> {dhir.replicated}, %dst: memref')
body = kernel[kernel.index('  %tmp ='):kernel.index('  return')]
second = re.sub(r'%([a-z][a-z0-9]*)',
                lambda m: {'src': '%src', 'filter': '%filter', 'dst': '%second'}.get(m[1], '%next_' + m[1]), body)
second = second.replace('linalg.add', 'linalg.mul')
tasks, emitted = lower(header + body + second + '  return\n}')
assert tasks.count('"dhir.task"') == 8
assert exchanges(emitted) == 4 and 'call @dhir_comm_allgather' not in emitted

# The same storage is overwritten between consumers. A previously delivered
# face cannot supply this later value. This case uses complete publications.
reuse = header + body[:body.index('  memref.dealloc')] + second[second.index('  linalg.mul'):].replace('%next_tmp', '%tmp') + '  return\n}'
tasks, emitted = lower(reuse, expected_faces=[])
assert tasks.count('memref.alloc() : memref<1x8x66x66xf32>') == 1
assert exchanges(emitted) == 0
assert emitted.count('call @dhir_comm_allgather') + emitted.count('call @dhir_comm_bcast') >= 2
