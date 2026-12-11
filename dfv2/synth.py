"""v7: physically modelled synthetic replication of the mobile Wi-Fi PLA benchmark, with END-TO-END power control.

Geometry. Bob and Mallory are static, d apart; Alice (receiver) moves. Each of L multipath clusters (exponential
power-delay profile, rms delay spread tau_rms) is a sum of N rays with random angles of departure psi_n (at the
transmitters) and arrival theta_n (at the receiver); cluster 0 also carries a specular component (Rician factor K).
A ray's phase evolves with the receiver's motion, 2*pi/lambda * int v(t) cos(theta_n - heading(t)) dt (Doppler),
and Mallory's ray differs from Bob's by the displacement phase 2*pi*d/lambda * cos(psi_n), so the two channels share
the same scatterers and decorrelate with d exactly as the ray geometry dictates. Large-scale power follows a slowly
varying shadowing process common to both transmitters (they are centimetres apart) plus a per-device offset.

Receiver. LLTF estimate on the 51 usable subcarriers with estimation noise at the frame's SNR (two LLTF symbols
averaged), receiver AGC to a fixed CSI level, optional receiver I/Q imbalance, and integer I/Q quantization
(8-bit for the ESP32-like receiver 'A', 12-bit for receiver 'B'). RSSI is reported in 1 dB steps, noise floor -95 dBm.

Power control is end-to-end: a transmit-power change of D dB shifts RSSI and SNR by D and changes the estimation
noise of the CSI (regenerated from the noise-free channel kept in fields['h_clean'])."""
from __future__ import annotations
import os
import numpy as np
from .data import Capture, SC_INDEX, N_SC

LAMBDA = 0.123
F_SC = 312.5e3 * SC_INDEX.astype(np.float64)     # subcarrier frequency offsets (Hz)
NOISE_DBM = -95.0
# synthetic environments: rms delay spread (s), Rician K (linear), mean RSSI (dBm), speed range (m/s), shadowing sd (dB)
ENVS = {1: dict(trms=30e-9, K=2.0, r0=-77.0, v=(0.25, 0.5), sh=5.0),
        2: dict(trms=50e-9, K=1.0, r0=-52.0, v=(0.12, 0.3), sh=5.0),
        3: dict(trms=20e-9, K=3.0, r0=-78.0, v=(0.2, 0.4), sh=3.5),
        4: dict(trms=80e-9, K=0.6, r0=-70.0, v=(0.2, 0.45), sh=4.5)}
# receivers: I/Q bit depth, AGC target, I/Q imbalance (amplitude, phase), and the depth of the receiver's own fixed
# frequency-response ripple (RF/baseband filter), which is common to every frame from every transmitter
RECEIVERS = {'A': dict(bits=8, agc=20.0, iq=(0.0, 0.0), rip=0.16, seed=7),
             'B': dict(bits=12, agc=300.0, iq=(0.06, np.deg2rad(4.0)), rip=0.14, seed=11)}


def rx_response(rx):
    r = RECEIVERS[rx]; g = np.random.default_rng(r['seed'])
    x = np.convolve(g.normal(size=N_SC + 14), np.hanning(15) / np.hanning(15).sum() * 3.0, 'valid')
    edge = 1.0 - 0.25 * (np.abs(np.linspace(-1, 1, N_SC)) ** 6)             # band-edge roll-off of the filter
    return edge * (1.0 + r['rip'] * x / (x.std() + 1e-12))


class World:
    """Scatterer geometry, receiver trajectory and shadowing for one capture (shared by Bob and Mallory)."""

    def __init__(self, env, dur_s, rng, n_clusters=8, n_rays=20):
        e = ENVS[env]
        self.e, self.rng = e, rng
        self.tau = np.arange(n_clusters) * 25e-9
        p = np.exp(-self.tau / e['trms']); self.p = p / p.sum()
        self.theta = rng.uniform(0, 2 * np.pi, (n_clusters, n_rays))      # AoA at the moving receiver
        # AoD at the transmitters: each cluster departs around its own mean direction with a 12 deg angular spread
        self.psi = rng.uniform(0, 2 * np.pi, (n_clusters, 1)) + np.deg2rad(12.0) * rng.normal(size=(n_clusters, n_rays))
        self.phi = rng.uniform(0, 2 * np.pi, (n_clusters, n_rays))
        self.theta0, self.psi0, self.phi0 = rng.uniform(0, 2 * np.pi, 3)
        # receiver motion: speed and heading as slow random processes on a 10 ms grid
        g = np.arange(0, dur_s + 1.0, 0.01)
        v = np.clip(np.cumsum(rng.normal(0, 0.01, len(g))) + rng.uniform(*e['v']), e['v'][0] * 0.5, e['v'][1] * 1.3)
        hd = np.cumsum(rng.normal(0, 0.02, len(g))) + rng.uniform(0, 2 * np.pi)
        self.g, self.vx, self.vy = g, v * np.cos(hd), v * np.sin(hd)
        self.px = np.concatenate([[0], np.cumsum(self.vx[:-1] * 0.01)])
        self.py = np.concatenate([[0], np.cumsum(self.vy[:-1] * 0.01)])
        # shadowing (dB), AR(1) with ~1.5 s correlation
        a = np.exp(-0.01 / 1.5); s = np.zeros(len(g)); s[0] = rng.normal(0, e['sh'])
        for k in range(1, len(g)):
            s[k] = a * s[k - 1] + np.sqrt(1 - a * a) * rng.normal(0, e['sh'])
        self.shadow = s

    def channel(self, t_s, disp):
        """Noise-free frequency response (n,51) at times t_s for a transmitter displaced by disp (m) from Bob."""
        px = np.interp(t_s, self.g, self.px); py = np.interp(t_s, self.g, self.py)
        k = 2 * np.pi / LAMBDA
        # ray phase: receiver displacement projected on the arrival direction + transmitter displacement on departure
        ph = k * (px[:, None, None] * np.cos(self.theta)[None] + py[:, None, None] * np.sin(self.theta)[None]) \
            + k * disp * np.cos(self.psi)[None] + self.phi[None]
        rays = np.exp(1j * ph).sum(2) / np.sqrt(ph.shape[2]) * np.sqrt(self.p)[None]               # (n, L), power p_l
        K = self.e['K']
        spec = np.exp(1j * (k * (px * np.cos(self.theta0) + py * np.sin(self.theta0)) + k * disp * np.cos(self.psi0) + self.phi0))
        taps = rays * np.sqrt(1.0 / (K + 1))
        taps[:, 0] += spec * np.sqrt(self.p[0] * K / (K + 1))
        H = taps @ np.exp(-2j * np.pi * self.tau[:, None] * F_SC[None, :])                       # (n, 51)
        return H / np.sqrt(np.mean(np.abs(H) ** 2) + 1e-12)


def estimate(Hc, snr_db, rx, rng):
    """LLTF estimate from the noise-free response Hc (n,51) at per-frame SNR (dB): noise, AGC, I/Q, quantization."""
    p = (np.abs(Hc) ** 2).mean(1, keepdims=True)
    s2 = p * 10 ** (-snr_db[:, None] / 10.0) / 2.0                     # two LLTF symbols averaged
    z = Hc + np.sqrt(s2 / 2) * (rng.normal(size=Hc.shape) + 1j * rng.normal(size=Hc.shape))
    z = z * rx_response(rx)[None]
    eps, dph = RECEIVERS[rx]['iq']
    if eps or dph:
        z = (1 + eps) * z.real + 1j * (1 - eps) * (z.imag * np.cos(dph) + z.real * np.sin(dph))
    z = z / (np.abs(z).mean(1, keepdims=True) + 1e-12) * RECEIVERS[rx]['agc']
    lim = 2 ** (RECEIVERS[rx]['bits'] - 1) - 1
    return (np.clip(np.round(z.real), -lim - 1, lim) + 1j * np.clip(np.round(z.imag), -lim - 1, lim)).astype(np.complex64)


def make_capture(name, env, d_m, dur_s, seed, rx='A', mallory=True):
    rng = np.random.default_rng(seed)
    w = World(env, dur_s, rng)
    # frame timing matched to the measured captures: Bob every ~11 ms (sd 0.45 ms, with 20% of intervals spread over
    # [8.2, 14.8] ms by MAC contention), Mallory every ~101 ms; 5% of frames lost
    nb = int(dur_s / 0.011) + 10
    ib = 0.011 + np.where(rng.random(nb) < 0.8, rng.normal(0, 4.5e-4, nb), rng.uniform(-2.8e-3, 3.8e-3, nb))
    tb = 0.02 + np.cumsum(ib); tb = tb[tb < dur_s]
    tb = tb[rng.random(len(tb)) > 0.05]
    if mallory:
        nm = int(dur_s / 0.101) + 5
        tm = rng.uniform(0.02, 0.12) + np.cumsum(0.101 + rng.normal(0, 1e-3, nm)); tm = tm[tm < dur_s]
        tm = tm[rng.random(len(tm)) > 0.05]
    else:
        tm = np.zeros(0)
    t = np.concatenate([tb, tm]); mal = np.concatenate([np.zeros(len(tb), bool), np.ones(len(tm), bool)])
    o = np.argsort(t); t, mal = t[o], mal[o]
    disp = np.where(mal, d_m, 0.0)
    H = np.zeros((len(t), N_SC), complex)
    for flag in (False, True):
        m = mal == flag
        if m.any():
            H[m] = w.channel(t[m], d_m if flag else 0.0)
    # received power: env mean + common shadowing + small-scale wideband power + per-device offset + small noise
    wide = 10 * np.log10((np.abs(H) ** 2).mean(1))
    dev = np.where(mal, rng.normal(0, 1.5), 0.0)
    r_true = w.e['r0'] + np.interp(t, w.g, w.shadow) + wide + dev
    rssi = np.round(r_true + rng.normal(0, 0.5, len(t))).astype(np.float32)
    snr = np.clip(r_true - NOISE_DBM, 0.0, 60.0)
    # per-device transmit frequency-response ripple (fixed per device)
    rip = {f: 1 + 0.04 * np.convolve(rng.normal(size=N_SC + 8), np.ones(9) / 3, 'valid') for f in (False, True)}
    Hc = H * np.where(mal[:, None], rip[True][None], rip[False][None])
    csi = estimate(Hc, snr, rx, rng)
    fields = dict(rssi=rssi, noise=np.full(len(t), NOISE_DBM, np.float32), real_s=t.astype(np.float32),
                  snr_true=snr.astype(np.float32), h_clean=Hc.astype(np.complex64))
    return Capture(name, mal, (t * 1e6).astype(np.float64), csi, rssi, fields['noise'], fields)


_CACHE = {}


def get(name, env, d_m, dur_s, seed, rx='A', mallory=True):
    key = (name, rx)
    if key not in _CACHE:
        _CACHE[key] = make_capture(name, env, d_m, dur_s, seed, rx, mallory)
    return _CACHE[key]


DIST_CM = [3, 6, 9, 12, 18, 24, 36]


def test_capture(s, dcm, rx='A'):
    rng = np.random.default_rng(100 * s + dcm)
    return get(f'syn_s{s}_{dcm}cm', s, dcm / 100.0, float(rng.uniform(25, 45)), 10_000 + 100 * s + dcm, rx)


def train_captures(scenarios=(1, 2, 3, 4), rx='A'):
    # one long training capture per environment (independent geometry seeds), impostor at 12 cm; as in the measured
    # benchmark, the environment-1 training capture has no impostor frames (environment 1 is a cross-environment test)
    return [(s, get(f'syn_train_s{s}', s, 0.12, 60.0, 90_000 + s, rx, mallory=(s != 1))) for s in scenarios]
