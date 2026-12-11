"""Smoke-test fixture only: rewrites ORIGINAL test captures in a 57-bin, seconds-timestamp schema
(a different layout from the paper's files) so that run_extval.py can be exercised end to end."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dfv2 import data as D
out = sys.argv[1]
for s, dcm in ((1, 12), (2, 18), (3, 24), (4, 36)):
    os.makedirs(os.path.join(out, f'room{s}'), exist_ok=True)
    with open(os.path.join(D.TEST_DIR, f'scenario{s}_{dcm}cm.csv'), encoding='utf-8', errors='replace') as fh, \
         open(os.path.join(out, f'room{s}', f'session_{dcm}.csv'), 'w', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['timestamp', 'mac', 'rssi', 'noise_floor', 'csi'])
        for line in fh:
            p = line.rstrip('\r\n').split(',')
            if len(p) < 28 or p[2] not in (D.BOB, D.MAL) or D._parse_csi(p[26]) is None:
                continue
            v = np.array(p[26].strip('[] ').split(), dtype=int)[:128]
            im, re = np.roll(v[0::2], 32), np.roll(v[1::2], 32)       # centred, index = k + 32
            k = np.arange(-28, 29) + 32
            pairs = np.stack([im[k], re[k]], 1).ravel()
            w.writerow([f'{float(p[19]) / 1e6:.6f}', p[2], p[4], p[15], '[' + ' '.join(map(str, pairs)) + ']'])
print('ok')
