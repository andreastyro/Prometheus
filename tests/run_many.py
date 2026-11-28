"""Run several scripts one after another, for one Modal session:

    python tests/run_many.py tests/a.py --flag + tests/b.py

Scripts are separated by "+"; each runs to the end even if an earlier one fails.
"""
import subprocess
import sys

cmds, cur = [], []
for a in sys.argv[1:]:
    if a == "+":
        cmds.append(cur)
        cur = []
    else:
        cur.append(a)
if cur:
    cmds.append(cur)
worst = 0
for c in cmds:
    print("\n### " + " ".join(c), flush=True)
    worst = max(worst, subprocess.run([sys.executable] + c).returncode)
sys.exit(worst)
