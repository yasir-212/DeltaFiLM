"""Capability-graded attack emulation on MEASURED test captures (applied to attack probes only).

All emulations act on quantities a transmitter can physically control:
  * context forging : transmit-power control so that the probe's RSSI/SNR change w.r.t. the reference follows
                      the legitimate distribution (the attacker perfectly matches Bob's received-power behaviour).
  * spectral shaping: per-subcarrier transmit pre-equalisation G_k (an OFDM/SDR transmitter can apply it) chosen
                      with ORACLE knowledge of the long-term mean amplitude responses of Bob->Alice and
                      Mallory->Alice, G_k = (E|H_B,k| / E|H_M,k|)^beta. beta=1 matches Bob's mean spectral shape.
                      This is an upper bound on a long-term-statistics attacker (it cannot track fast fading).
  * timing          : the attacker transmits immediately after Bob's frame to minimise the reference age
                      (evaluated by restricting attack probes to the youngest age bin).
  * position        : near-field placement (0.25 lambda files).
Receiver-hardware shift (different receiver front end, no retraining): smooth per-subcarrier gain ripple,
I/Q imbalance and coarser CSI quantisation applied to BOTH reference and probe.
"""
from __future__ import annotations

import numpy as np

from . import features as F
from .data import SC_INDEX


def forge_context(d, rng):
    d = {k: v.copy() for k, v in d.items()}
    att = np.where(d['y'] == 1)[0]
    leg = np.where(d['y'] == 0)[0]
    pick = rng.choice(leg, size=len(att), replace=True)
    snr_change = d['ctx'][pick, 2] - d['ctx'][pick, 1]
    d['ctx'][att, 2] = d['ctx'][att, 1] + snr_change
    d['ctx'][att, 3] = d['ctx'][pick, 3]
    d['ctx'][att, 4] = np.abs(d['ctx'][pick, 3])  # |dRSSI| must be forged consistently with dRSSI
    return d


def spectral_shaping(d, view, beta=1.0):
    d = {k: v.copy() for k, v in d.items()}
    cap = view.cap
    raw = view.amp_raw
    gB = raw[~cap.is_mal].mean(0)
    gM = raw[cap.is_mal].mean(0)
    G = (gB / (gM + 1e-6)) ** beta
    att = np.where(d['y'] == 1)[0]
    d['xp'][att] = F.minmax(raw[d['prb'][att]] * G[None, :])
    g = d['pgain'] if 'pgain' in d else np.ones_like(d['xp'])
    g[att] = g[att] * G[None, :]
    d['pgain'] = g  # per-subcarrier gain applied to the probe (lets raw/phase features follow the attack)
    return d


def self_identical(d):
    """Observation-space diagnostic (NOT a physical attack): attack probe := reference CSI."""
    d = {k: v.copy() for k, v in d.items()}
    att = d['y'] == 1
    d['xp'][att] = d['xr'][att]
    return d


def _smooth_ripple(rng, sigma, n=51, corr=6.0):
    z = rng.standard_normal(n + 40)
    k = np.exp(-0.5 * (np.arange(-20, 21) / corr) ** 2)
    s = np.convolve(z, k / np.sqrt((k ** 2).sum()), mode='same')[20:20 + n]
    return np.exp(sigma * s)


def receiver_shift(d, view, kind, level, rng):
    """Re-derive both amplitudes from complex CSI after a receiver-hardware transformation."""
    d = {k: v.copy() for k, v in d.items()}
    c = view.cap.csi.astype(np.complex128)
    if kind == 'ripple':
        c = c * _smooth_ripple(rng, level)[None, :]
    elif kind == 'iq':
        eps, phi = level, np.deg2rad(10 * level / 0.1)
        mu = np.cos(phi) + 1j * eps * np.sin(phi)
        nu = eps * np.cos(phi) - 1j * np.sin(phi)
        idx = {int(k): i for i, k in enumerate(SC_INDEX)}
        mir = np.array([idx.get(-int(k), i) for i, k in enumerate(SC_INDEX)])
        c = mu * c + nu * np.conj(c[:, mir])
    elif kind == 'quant':
        q = level  # effective scale reduction before int8 rounding
        c = (np.round(c.real / q) + 1j * np.round(c.imag / q)) * q
    amp = F.minmax(np.abs(c).astype(np.float32))
    d['xr'] = amp[d['ref']]
    d['xp'] = amp[d['prb']]
    return d
