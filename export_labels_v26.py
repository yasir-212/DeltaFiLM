"""v26 (round-3 review P2-5): export the test labels of both protocols, so that recompute_tables_v26.py can rebuild
Tables 4, 5 and 8 from the shipped per-frame scores alone (no dataset, no checkpoints). Output res/repro_v26/labels.npz
with keys '<protocol>|<capture>' -> y (1 = impostor pair)."""
import sys
import numpy as np
sys.path.insert(0, '/home/claude/work')
from dfv2 import dataset as DS, data as D
out = {}
for p in ['short', 'mixed']:
    for s, dc, _ in D.test_files():
        out[f'{p}|{s}_{dc}'] = DS.build_test_file(s, dc, p, seed=0)[0]['y'].astype(np.int8)
np.savez_compressed('/home/claude/work/res/repro_v26/labels.npz', **out)
print({p: sum(len(v) for k, v in out.items() if k.startswith(p)) for p in ['short', 'mixed']})
