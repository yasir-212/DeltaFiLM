"""Clean loader for the Guo-Zhang-Hong mobile Wi-Fi CSI PLA dataset (IEEE DataPort 10.21227/2j1g-h736).

Each CSV row is one received frame logged by an ESP32 receiver (Alice). Field layout (0-based):
  0 START | 1 role | 2 MAC | 3 flag | 4 rssi | 5 rate | 6 sig_mode | 7 mcs | 8 cwb | 9 smoothing
  10 not_sounding | 11 aggregation | 12 stbc | 13 fec_coding | 14 sgi | 15 noise_floor | 16 ampdu_cnt
  17 channel | 18 secondary_channel | 19 local_timestamp (us) | 20 ant | 21 sig_len | 22 rx_state
  23 real_time_set | 24 real_timestamp (s) | 25 len | 26 CSI_DATA (128 int8: imag,real x 64) | 27 END

NOTE: the original code base read field 13 as "SGI" (it is fec_coding) and field 21 as "antenna"
(it is sig_len, the PSDU length). Both mislabels are corrected here.

Ground truth: Bob (legitimate LoPy4) transmits with MAC 24:0A:C4:C7:30:90 every ~11 ms; Mallory (second
LoPy4) transmits with its OWN MAC 24:0A:C4:C7:41:24 every ~101 ms. MAC spoofing is emulated offline: the
detector never sees the MAC, which is used only as ground truth.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import numpy as np

BOB = '24:0A:C4:C7:30:90'
MAL = '24:0A:C4:C7:41:24'
# 64-point LLTF -> after fftshift remove guard/DC/contaminated bins -> 51 subcarriers
_INVALID_SC = np.array([0, 1, 2, 3, 4, 5, 32, 33, 59, 60, 61, 62, 63])
_VALID_SC = np.setdiff1d(np.arange(64), _INVALID_SC)
SC_INDEX = (_VALID_SC - 32).astype(np.int32)  # logical subcarrier indices (-26..26 minus DC/1)
N_SC = len(_VALID_SC)  # 51

FIELDS = dict(rssi=4, rate=5, sig_mode=6, mcs=7, cwb=8, smoothing=9, not_sounding=10, aggregation=11,
              stbc=12, fec=13, sgi=14, noise=15, channel=17, local_us=19, ant=20, sig_len=21,
              rx_state=22, real_s=24, csi_len=25)

ROOT = os.environ.get('DFV2_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
TRAIN_DIR = os.path.join(ROOT, 'ExperimentalTrainingDataset')
TEST_DIR = os.path.join(ROOT, 'ExperimentalTestDataset')
DISTANCES_CM = [3, 6, 9, 12, 18, 24, 36]
LAMBDA_CM = 12.3  # 2.4 GHz (channel 11, 2.462 GHz) wavelength ~ 12.2 cm; paper uses d/lambda0 grid
D_OVER_LAMBDA = {3: 0.25, 6: 0.5, 9: 0.75, 12: 1.0, 18: 1.5, 24: 2.0, 36: 3.0}
SCEN_NAME = {1: 'S1 corridor A', 2: 'S2 office', 3: 'S3 corridor B', 4: 'S4 apartment'}

# Training captures. scenario2_training1.csv and scenario3_training1.csv are byte-identical to the
# test files scenario2_36cm.csv and scenario3_36cm.csv (verified by MD5), so they are EXCLUDED.
TRAIN_FILES = {1: ['scenario1_training.csv'], 2: ['scenario2_training2.csv'],
               3: ['scenario3_training2.csv'], 4: ['scenario4_training.csv']}
EXCLUDED_DUPLICATES = {'scenario2_training1.csv': 'scenario2_36cm.csv',
                       'scenario3_training1.csv': 'scenario3_36cm.csv'}


def test_files():
    return [(s, d, f'scenario{s}_{d}cm.csv') for s in (1, 2, 3, 4) for d in DISTANCES_CM]


@dataclass
class Capture:
    name: str
    is_mal: np.ndarray      # (N,) bool ground truth (probe from Mallory)
    t_us: np.ndarray        # (N,) float64 receiver local timestamp, microseconds
    csi: np.ndarray         # (N, 51) complex64 LLTF CSI
    rssi: np.ndarray        # (N,) float32 dBm
    noise: np.ndarray       # (N,) float32 dBm
    fields: dict            # other per-frame fields (protocol metadata)

    @property
    def amp(self):
        return np.abs(self.csi).astype(np.float32)

    @property
    def snr(self):
        return (self.rssi - self.noise).astype(np.float32)

    def __len__(self):
        return len(self.t_us)


def _parse_csi(body: str):
    b = body.strip()
    if b.startswith('['):
        b = b[1:]
    if b.endswith(']'):
        b = b[:-1]
    try:
        v = np.array([int(x) for x in b.split()], dtype=np.int64)
    except ValueError:  # a few rows contain corrupted tokens such as '5-25'
        return None
    if v.size != 128 or np.any(np.abs(v) > 128):  # int8 payload; anything else is a logging error
        return None
        return None
    c = (v[1::2].astype(np.float32) + 1j * v[0::2].astype(np.float32))  # ESP32: imag first
    c = np.roll(c, 32)
    return c[_VALID_SC].astype(np.complex64)


def load_capture(path: str, dedup: bool = True) -> Capture:
    """Parse one capture. Keeps Bob/Mallory frames only. Applies the source protocol's duplicate filter:
    a frame is dropped if it follows the previous frame of the same MAC by < Ts/2 (Ts=10 ms Bob, 100 ms
    Mallory), which removes MAC-layer retransmissions."""
    rows = []
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            p = line.rstrip('\r\n').split(',')
            if len(p) < 28 or p[2] not in (BOB, MAL):
                continue
            c = _parse_csi(p[26])
            if c is None:
                continue
            rows.append((p, c))
    is_mal = np.array([r[0][2] == MAL for r in rows])
    t_us = np.array([float(r[0][FIELDS['local_us']]) for r in rows])
    real_s = np.array([float(r[0][FIELDS['real_s']]) for r in rows])
    keep = np.ones(len(rows), bool)
    if dedup:
        last = {False: None, True: None}
        for i in range(len(rows)):
            m = bool(is_mal[i])
            ts = 0.1 if m else 0.01
            if last[m] is not None and (real_s[i] - real_s[last[m]]) <= ts / 2:
                keep[i] = False
            last[m] = i  # compare to previous raw same-MAC frame (source protocol)
    rows = [r for r, k in zip(rows, keep) if k]
    is_mal, t_us = is_mal[keep], t_us[keep]
    # local_us is a 32-bit microsecond counter: unwrap if it wraps
    d = np.diff(t_us)
    if np.any(d < -1e9):
        t_us = t_us + np.concatenate([[0], np.cumsum(np.where(d < -1e9, 2 ** 32, 0))])
    csi = np.stack([r[1] for r in rows])
    f = {k: np.array([float(r[0][i]) for r in rows], dtype=np.float32)
         for k, i in FIELDS.items() if k not in ('local_us',)}
    return Capture(os.path.basename(path), is_mal, t_us, csi, f['rssi'], f['noise'], f)


_CACHE: dict = {}


def get(path: str) -> Capture:
    if path not in _CACHE:
        cache_dir = os.path.join(ROOT, '_cache')
        os.makedirs(cache_dir, exist_ok=True)
        key = hashlib.md5(open(path, 'rb').read()).hexdigest()[:12]
        cp = os.path.join(cache_dir, os.path.basename(path) + f'.{key}.npz')
        if os.path.isfile(cp):
            z = np.load(cp, allow_pickle=False)
            fields = {k[2:]: z[k] for k in z.files if k.startswith('f_')}
            _CACHE[path] = Capture(os.path.basename(path), z['is_mal'], z['t_us'], z['csi'], z['rssi'], z['noise'], fields)
        else:
            c = load_capture(path)
            np.savez(cp, is_mal=c.is_mal, t_us=c.t_us, csi=c.csi, rssi=c.rssi, noise=c.noise,
                     **{'f_' + k: v for k, v in c.fields.items()})
            _CACHE[path] = c
    return _CACHE[path]


def test_capture(s: int, d: int) -> Capture:
    return get(os.path.join(TEST_DIR, f'scenario{s}_{d}cm.csv'))


def train_captures(scenarios=(1, 2, 3, 4)):
    out = []
    for s in scenarios:
        for f in TRAIN_FILES[s]:
            out.append((s, get(os.path.join(TRAIN_DIR, f))))
    return out


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def verify_no_train_test_duplicates():
    """Returns list of (train, test) byte-identical pairs among the files actually used."""
    used_tr = {f: md5(os.path.join(TRAIN_DIR, f)) for s in TRAIN_FILES for f in TRAIN_FILES[s]}
    te = {f: md5(os.path.join(TEST_DIR, f)) for _, _, f in test_files()}
    return [(a, b) for a, ha in used_tr.items() for b, hb in te.items() if ha == hb]
