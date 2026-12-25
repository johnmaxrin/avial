"""Add an independent buffer linalg sibling to each alias kernel."""
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
if source.count('    return\n') != 3:
    raise ValueError('expected all three alias kernels')
Path(sys.argv[2]).write_text(source.replace('    return\n', '''    %scratch = memref.alloc() : memref<8xi32>
    %zero = arith.constant 0 : i32
    linalg.fill ins(%zero : i32) outs(%scratch : memref<8xi32>)
    memref.dealloc %scratch : memref<8xi32>
    return\n'''))
