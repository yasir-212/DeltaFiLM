"""Per-packet representations, relational pair tensors, context vectors and handcrafted pair features."""
from __future__ import annotations

import numpy as np

from .data import Capture

RATIO_EPS, RATIO_CLIP = 0.1, 10.0


def minmax(a):
    lo = a.min(1, keepdims=True)
    hi = a.max(1, keepdims=True)
    return ((a - lo) / (hi - lo + 1e-8)).astype(np.float32)


def phase_sanitize(c):
    """Remove per-packet linear phase (STO / sampling offset) and constant phase (CFO / PLL) by least squares
    on the unwrapped phase over the 51 subcarrier indices; returns unit-power complex CSI."""
    from .data import SC_INDEX
    k = SC_INDEX.astype(np.float64)
    ph = np.unwrap(np.angle(c).astype(np.float64), axis=1)
    kc = k - k.mean()
    a = ((ph - ph.mean(1, keepdims=True)) * kc).sum(1) / (kc ** 2).sum()
    b = ph.mean(1) - a * k.mean()
    out = c * np.exp(-1j * (a[:, None] * k[None, :] + b[:, None]))
    out = out / (np.sqrt((np.abs(out) ** 2).mean(1, keepdims=True)) + 1e-8)
    return out.astype(np.complex64)


class PacketView:
    """Precomputed per-packet representations for one capture."""

    def __init__(self, cap: Capture):
        self.cap = cap
        self.amp = minmax(cap.amp)                    # (N,51) in [0,1]
        self.amp_raw = cap.amp
        self.cs = phase_sanitize(cap.csi)              # (N,51) complex, unit power
        self.snr = cap.snr
        self.rssi = cap.rssi
        self.t_ms = cap.t_us / 1e3


def relational(xr, xp):
    """(N,51) x2 -> (N,4,51): [ref, probe, probe-ref, clip(probe/(ref+eps))]."""
    d = xp - xr
    r = np.clip(xp / (xr + RATIO_EPS), 0.0, RATIO_CLIP)
    return np.stack([xr, xp, d, r], 1).astype(np.float32)


def phase_relational(cr, cp):
    """Sanitized-phase relation: wrapped phase of probe * conj(ref) per subcarrier, as (cos, sin)."""
    z = cp * np.conj(cr)
    ang = np.angle(z)
    return np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32)


# Context vector. Index meaning is fixed so ablations can drop columns.
CTX_NAMES = ['log_age', 'snr_ref', 'snr_probe', 'drssi', 'abs_drssi']
AGE_CLIP = (5.0, 100.0)


def context(view: PacketView, ref, prb, age_ms):
    snr_r = view.snr[ref]
    snr_p = view.snr[prb]
    drssi = view.rssi[prb] - view.rssi[ref]
    age = np.clip(age_ms, AGE_CLIP[0], AGE_CLIP[1])  # outside the trained range age is uninformative by design
    return np.stack([np.log(age), snr_r / 10.0, snr_p / 10.0, drssi / 3.0, np.abs(drssi) / 3.0], 1).astype(np.float32)


def handcrafted(view: PacketView, ref, prb, age_ms, use_rssi=True):
    """Feature vector for the gradient-boosting baseline (no timing used except the label-independent age)."""
    xr, xp = view.amp[ref], view.amp[prb]
    d = xp - xr
    a, b = xr - xr.mean(1, keepdims=True), xp - xp.mean(1, keepdims=True)
    pc = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    cr, cp = view.cs[ref], view.cs[prb]
    cc = np.abs((cp * np.conj(cr)).mean(1))
    ar, ap = view.amp_raw[ref], view.amp_raw[prb]
    lr = np.log(ar + 1) - np.log(ap + 1)
    lr = lr - lr.mean(1, keepdims=True)
    f = [1 - pc, cc, np.abs(d).mean(1), (d ** 2).mean(1), np.abs(d).max(1), d.std(1),
         np.abs(np.diff(d, axis=1)).mean(1), lr.std(1), np.abs(lr).max(1),
         np.log(np.clip(age_ms, *AGE_CLIP)), view.snr[ref], view.snr[prb]]
    # coarse per-band differences (8 bands)
    for band in np.array_split(np.arange(xr.shape[1]), 8):
        f.append(np.abs(d[:, band]).mean(1))
    if use_rssi:
        f.append(view.rssi[prb] - view.rssi[ref])
    return np.stack(f, 1).astype(np.float32)
