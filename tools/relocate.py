"""Rewrite the absolute project root used by the analysis scripts (/home/claude/work) to this package's folder.
Run once after unpacking:  python3 tools/relocate.py   (idempotent; touches only .py and .sh files)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = '/home/claude/work'
n = 0
for dp, _, fs in os.walk(ROOT):
    for f in fs:
        if f.endswith(('.py', '.sh')) and f != 'relocate.py':
            p = os.path.join(dp, f)
            s = open(p, encoding='utf-8').read()
            if OLD in s and ROOT != OLD:
                open(p, 'w', encoding='utf-8').write(s.replace(OLD, ROOT))
                n += 1
print(f'relocated {n} files to {ROOT}')
