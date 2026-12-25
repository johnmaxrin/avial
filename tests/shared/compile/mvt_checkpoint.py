"""Exercise the task verifier without relying on a later pass to fail."""

from pathlib import Path
import re
import subprocess
import sys


compiler, checkpoint = sys.argv[1:]
text = Path(checkpoint).read_text()
interval = 'outRanges = array<i64: 7, 14>'
matching = [line for line in text.splitlines() if interval in line]
if len(matching) != 1 or 'shardGroup =' not in matching[0]:
    sys.exit('expected one advanced second-owner MVT task for [7,14)')
task = matching[0]
operands = re.search(r'"dhir.task"\(([^)]+)\)', task).group(1)
# x1 and x2 have the same dynamic memref type. Keep the written x1 slice
# and all accesses unchanged while claiming the logical destination is x2.
if not operands.endswith(', %arg1'):
    sys.exit('expected the first MVT destination as actualBuffer')

errors = []
for label, changed in [
    ('short', task.replace(interval, 'outRanges = array<i64: 8, 14>')),
    ('shifted', task.replace(interval, 'outRanges = array<i64: 8, 15>')),
    ('wrong-buffer', task.replace(operands, operands.removesuffix('%arg1') + '%arg2')),
]:
    if task == changed or text.count(task) != 1:
        sys.exit(f'{label}: failed to mutate exactly one task')
    bad = Path(f'{checkpoint}.{label}.mlir')
    bad.write_text(text.replace(task, changed))
    result = subprocess.run([compiler, bad], text=True, capture_output=True, timeout=30)
    if result.returncode <= 0 or not re.search(r'error: .*region mismatch', result.stderr):
        errors.append(f'{label}: expected a region mismatch diagnostic, '
                      f'got exit {result.returncode}\n{result.stderr}')
if errors:
    sys.exit('\n'.join(errors))
