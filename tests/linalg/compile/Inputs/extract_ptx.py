"""Prints the PTX (assembly = "...") that gpu.binary @NAME embeds in an MLIR file.

Usage: extract_ptx.py file.mlir NAME
"""
import re
import sys


def unescape(s):
    # MLIR string attributes escape bytes as \XX (hex), plus \\ and \".
    out, i = bytearray(), 0
    while i < len(s):
        if s[i] == "\\":
            if s[i + 1] in '\\"':
                out.append(ord(s[i + 1]))
                i += 2
            else:
                out.append(int(s[i + 1:i + 3], 16))
                i += 3
        else:
            out += s[i].encode()
            i += 1
    return out.decode()


text = open(sys.argv[1]).read()
m = re.search(r'gpu\.binary @' + re.escape(sys.argv[2]) + r'\b.*?assembly = "((?:[^"\\]|\\.)*)"', text)
if not m:
    sys.exit(f"no gpu.binary @{sys.argv[2]} with assembly in {sys.argv[1]}")
sys.stdout.write(unescape(m.group(1)))
