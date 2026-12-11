"""Loader for independent ESP32 LLTF CSI recordings (pre-registered rules: extval/PROTOCOL.md, Sec. 4).

Produces dfv2.data.Capture objects (51 subcarriers with the paper's frequency indices) so that the paper's own
pair builders, feature code and models are used unchanged. Untrusted input: parse only, never execute.
"""
from __future__ import annotations

import csv
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dfv2.data import Capture, SC_INDEX, _VALID_SC  # noqa: E402

csv.field_size_limit(10 ** 8)
ALIASES = {
    'mac': ['mac', 'src_mac', 'source_mac', 'tx_mac', 'transmitter', 'transmitter_mac', 'sender', 'addr', 'address', 'ta'],
    't': ['timestamp_us', 'local_timestamp', 'time_us', 'timestamp', 'ts', 'time', 'real_timestamp', 'epoch'],
    'rssi': ['rssi'],
    'noise': ['noise_floor', 'noise', 'nf', 'noisefloor'],
    'csi': ['csi_data', 'csi', 'data', 'csi_raw', 'raw_csi'],
    'group': ['room', 'environment', 'env', 'scenario', 'location'],
    'rx': ['rx', 'receiver', 'rx_id', 'rx_mac', 'sniffer', 'node'],
}
ESP_LAYOUT = dict(mac=2, rssi=4, noise=15, t=19, csi=26)  # header-less ESP32-CSI-Tool rows (dfv2/data.py)
LAYOUTS = {  # n int8 values -> logical subcarrier index of each complex bin (None = 64-bin FFT order)
    128: None, 256: None, 384: None,
    114: np.arange(-28, 29),
    112: np.r_[np.arange(-28, 0), np.arange(1, 29)],
    106: np.arange(-26, 27),
    104: np.r_[np.arange(-26, 0), np.arange(1, 27)],
    102: SC_INDEX,
}
_INT = re.compile(r'-?\d+')


def parse_csi(txt):
    if txt is None:
        return None
    tok = _INT.findall(txt)
    n = len(tok)
    if n not in LAYOUTS:
        return None
    v = np.array(tok, dtype=np.int64)
    if np.any(v < -128) or np.any(v > 127):
        return None
    if LAYOUTS[n] is None:
        v = v[:128]
        c = v[1::2].astype(np.float32) + 1j * v[0::2].astype(np.float32)
        return np.roll(c, 32)[_VALID_SC].astype(np.complex64)
    c = v[1::2].astype(np.float32) + 1j * v[0::2].astype(np.float32)
    k = LAYOUTS[n]
    pos = {int(kk): i for i, kk in enumerate(k)}
    return c[[pos[int(s)] for s in SC_INDEX]].astype(np.complex64)


def _find(header, key):
    h = [x.strip().lower() for x in header]
    for a in ALIASES[key]:
        if a in h:
            return h.index(a)
    return None


def _time_us(raw, colname):
    raw = np.asarray(raw, dtype=np.float64)
    name = (colname or '').lower()
    if 'us' in name.split('_') or name.endswith('_us') or name == 'local_timestamp':
        t = raw
    else:
        frac = np.any(np.abs(raw - np.round(raw)) > 1e-9)
        mx = np.nanmax(raw)
        if frac and mx < 1e10:
            t = raw * 1e6
        elif 1e11 <= mx < 1e14:
            t = raw * 1e3
        else:
            t = raw
    d = np.diff(t)
    if np.any(d < -1e9):  # 32-bit microsecond counter wrap
        t = t + np.concatenate([[0], np.cumsum(np.where(d < -1e9, 2.0 ** 32, 0))])
    return t


def read_file(path):
    """Returns list of row dicts (mac, t_raw, rssi, noise, csi, group, rx) and counts."""
    cnt = Counter()
    out = []
    with open(path, 'r', encoding='utf-8', errors='replace', newline='') as fh:
        first = fh.readline()
        fh.seek(0)
        rd = csv.reader(fh)
        if first.startswith('CSI_DATA'):
            idx, tname = dict(ESP_LAYOUT), 'local_timestamp'
            idx.update(group=None, rx=None)
        else:
            header = next(rd)
            idx = {k: _find(header, k) for k in ALIASES}
            tname = header[idx['t']].strip() if idx['t'] is not None else None
            if idx['mac'] is None or idx['t'] is None or idx['csi'] is None or idx['rssi'] is None:
                cnt['file_missing_columns'] += 1
                return [], cnt, None
        for p in rd:
            cnt['rows'] += 1
            try:
                c = parse_csi(p[idx['csi']])
                if c is None:
                    cnt['drop_csi'] += 1
                    continue
                out.append(dict(mac=p[idx['mac']].strip().upper(), t=float(p[idx['t']]), rssi=float(p[idx['rssi']]),
                                noise=float(p[idx['noise']]) if idx.get('noise') is not None else np.nan, csi=c,
                                group=p[idx['group']].strip() if idx.get('group') is not None else None,
                                rx=p[idx['rx']].strip() if idx.get('rx') is not None else None))
            except (IndexError, ValueError):
                cnt['drop_field'] += 1
    cnt['kept'] = len(out)
    return out, cnt, tname


def dedup_mask(t_us):
    """Per-MAC Ts/2 rule with Ts = median inter-frame interval (PROTOCOL Sec. 4.5)."""
    keep = np.ones(len(t_us), bool)
    if len(t_us) < 3:
        return keep
    ts = np.median(np.diff(t_us))
    last = t_us[0]
    for i in range(1, len(t_us)):
        if t_us[i] - last < ts / 2:
            keep[i] = False
        last = t_us[i]  # compare with previous raw frame of the same MAC (source protocol)
    return keep


def list_files(root):
    fs = []
    for dp, _, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith('.csv'):
                fs.append(os.path.join(dp, f))
    return sorted(fs)


def dir_groups(root, files):
    rel = [os.path.relpath(f, root).split(os.sep)[:-1] for f in files]
    depth = max((len(r) for r in rel), default=0)
    for lv in range(depth):
        vals = [r[lv] if len(r) > lv else '' for r in rel]
        if len(set(vals)) > 1:
            return vals
    return None


def load_recordings(root, min_frames=100, dedup=True):
    """-> list of dict(name, group, tx={mac: (t_us, csi, rssi, noise)}), counts."""
    files = list_files(root)
    dg = dir_groups(root, files)
    recs, counts = [], Counter()
    counts['files'] = len(files)
    for fi, f in enumerate(files):
        rows, cnt, tname = read_file(f)
        counts.update(cnt)
        if not rows:
            continue
        byrx = defaultdict(list)
        for r in rows:
            byrx[r['rx']].append(r)
        for rx, rr in byrx.items():
            t_all = _time_us([r['t'] for r in rr], tname)
            order = np.argsort(t_all, kind='stable')
            t_all = t_all[order]
            rr = [rr[i] for i in order]
            g_col = Counter(r['group'] for r in rr if r['group']).most_common(1)
            group = g_col[0][0] if g_col else (dg[fi] if dg is not None else None)
            name = os.path.relpath(f, root) + (f'#{rx}' if rx else '')
            group = group or name
            rssi_all = np.array([r['rssi'] for r in rr], np.float32)
            noise_all = np.array([r['noise'] for r in rr], np.float32)
            if np.all(np.isnan(noise_all)):
                noise_all[:] = np.median(rssi_all) - 30.0
                counts['noise_fallback_recordings'] += 1
            macs = np.array([r['mac'] for r in rr])
            tx = {}
            for m in sorted(set(macs)):
                i = np.where(macs == m)[0]
                if dedup:
                    i = i[dedup_mask(t_all[i])]
                if len(i) < min_frames:
                    continue
                tx[m] = (t_all[i], np.stack([rr[j]['csi'] for j in i]), rssi_all[i], noise_all[i])
            counts['recordings'] += 1
            counts['transmitters'] += len(tx)
            if len(tx) >= 2:
                recs.append(dict(name=name, group=str(group), tx=tx))
    return recs, counts


def streams(rec):
    """Ordered (Bob, Mallory) streams of one recording (PROTOCOL Sec. 5.1) as Capture objects."""
    macs = sorted(rec['tx'])
    n = len(macs)
    out = []
    for k in range(n if n > 2 else 2):
        b, m = macs[k % n], macs[(k + 1) % n]
        tb, cb, rb, nb = rec['tx'][b]
        tm, cm, rm, nm = rec['tx'][m]
        lo, hi = max(tb[0], tm[0]), min(tb[-1], tm[-1])
        ib, im = (tb >= lo) & (tb <= hi), (tm >= lo) & (tm <= hi)
        if ib.sum() < 50 or im.sum() < 50:
            continue
        t = np.concatenate([tb[ib], tm[im]])
        o = np.argsort(t, kind='stable')
        mal = np.concatenate([np.zeros(ib.sum(), bool), np.ones(im.sum(), bool)])[o]
        csi = np.concatenate([cb[ib], cm[im]])[o]
        rssi = np.concatenate([rb[ib], rm[im]])[o]
        noise = np.concatenate([nb[ib], nm[im]])[o]
        name = f'{rec["name"]}|{b}->{m}'
        out.append(Capture(name, mal, t[o].astype(np.float64), csi, rssi, noise, {'rssi': rssi, 'noise': noise}))
    return out
