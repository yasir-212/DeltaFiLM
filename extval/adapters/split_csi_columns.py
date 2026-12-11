"""Format adapter (deviation D1/D2 in res_ext/<tag>/deviations.md; written before any detector was run on the data).

Some ESP32-CSI-Tool exports store the CSI array across columns CSI_DATA1..CSI_DATAn as floats, which the frozen
loader (extval/load_multitx.py) cannot read. This script rewrites such a CSV into the generic schema the frozen loader
reads (mac, local_timestamp, rssi, noise_floor, csi_data) and changes nothing else:
  * csi_data = the first min(len, stored columns) CSI_DATA values, as integers. Exports that store only 128 columns
    keep the first 128 int8 values of every frame, which are the 64-bin LLTF that the paper uses (ESP32 buffer order:
    LLTF, then HT-LTF, then STBC-HT-LTF); rows with non-integer values are dropped;
  * a board reboot (local_timestamp jumps back by > 1 s without a 32-bit wrap) starts a new output file, because the
    frozen loader assumes one clock per recording (D2).
Usage: python3 -I split_csi_columns.py <input.csv or -> <out_dir> <name>
Reads untrusted text only; never executes it.
"""
import csv
import os
import sys

csv.field_size_limit(10 ** 8)
src, out_dir, name = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
fh = sys.stdin if src == '-' else open(src, newline='', encoding='utf-8', errors='replace')
rd = csv.reader(fh)
h = next(rd)
ix = {k.strip(): i for i, k in enumerate(h)}
cols = [ix[f'CSI_DATA{j}'] for j in range(1, 1000) if f'CSI_DATA{j}' in ix]
stats = dict(rows=0, kept=0, bad=0, sessions=1, wraps=0)
sess, prev, w, fo = 0, None, None, None


def open_session(k):
    f = open(os.path.join(out_dir, f'{name}_s{k:02d}.csv'), 'w', newline='')
    wr = csv.writer(f)
    wr.writerow(['mac', 'local_timestamp', 'rssi', 'noise_floor', 'csi_data'])
    return f, wr


fo, w = open_session(0)
for p in rd:
    stats['rows'] += 1
    try:
        n = min(int(float(p[ix['len']])), len(cols))   # exports that keep only the first 128 values keep the LLTF
        vals = [float(p[c]) for c in cols[:n]]
        if len(vals) != n or any(v != int(v) for v in vals):
            stats['bad'] += 1
            continue
        t = float(p[ix['local_timestamp']])
    except (ValueError, IndexError, KeyError):
        stats['bad'] += 1
        continue
    if prev is not None and t < prev - 1e6:
        if prev > 4.0e9 and t < 0.3e9:
            stats['wraps'] += 1          # 32-bit microsecond wrap: same clock, the frozen loader unwraps it
        else:
            fo.close()
            sess += 1
            stats['sessions'] += 1
            fo, w = open_session(sess)
    prev = t
    w.writerow([p[ix['mac']].strip(), p[ix['local_timestamp']].split('.')[0], p[ix['rssi']].split('.')[0],
                p[ix['noise_floor']].split('.')[0], '[' + ' '.join(str(int(v)) for v in vals) + ']'])
    stats['kept'] += 1
fo.close()
print(name, stats)
