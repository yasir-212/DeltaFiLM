"""Channel-prediction PLA baselines (reference-aging compensation), CSI only, label-free.

LinPred:   per-subcarrier least-squares line through the L most recent trusted Bob frames (reference included),
           extrapolated to the probe time with damping gamma; score = whitened squared residual (NP) or Pearson distance.
NeuralPred: MLP forecaster trained by MSE on Bob->Bob frame sequences of the training blocks (no impostor data):
           input = L most recent Bob amplitude vectors, their ages relative to the reference, and the reference age;
           output = predicted probe amplitude; score = whitened squared residual.
Both follow the channel extrapolation / prediction idea of [cheng2026apeg, guo2026consecutive]; they are our
re-implementations of that family, not the authors' code.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


def bob_history(cap, ref, L):
    """(n, L) indices of the L most recent Bob frames up to and including each reference (oldest first)."""
    bob = np.where(~cap.is_mal)[0]
    pos = np.searchsorted(bob, ref)
    pos = np.where((pos < len(bob)) & (bob[np.minimum(pos, len(bob) - 1)] == ref), pos, np.maximum(pos - 1, 0))
    idx = pos[:, None] + np.arange(-L + 1, 1)[None, :]
    return bob[np.clip(idx, 0, len(bob) - 1)]


def linpred(view, ref, prb, L=3, gamma=1.0):
    H = bob_history(view.cap, ref, L)                         # (n, L)
    t = view.t_ms[H]                                          # (n, L)
    X = view.amp[H]                                           # (n, L, 51)
    tr_ = view.t_ms[ref][:, None]
    tc = t - t.mean(1, keepdims=True)
    den = (tc ** 2).sum(1, keepdims=True)
    num = (tc[..., None] * (X - X.mean(1, keepdims=True))).sum(1)    # (n, 51)
    slope = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)    # den: (n, 1)
    xr = view.amp[ref]
    dt = (view.t_ms[prb] - view.t_ms[ref])[:, None]
    return np.clip(xr + gamma * slope * dt, 0.0, 1.0)         # (n, 51)


def score(xhat, xp, kind, sigma=None):
    if kind == 'pearson':
        a = xhat - xhat.mean(1, keepdims=True)
        b = xp - xp.mean(1, keepdims=True)
        c = (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1) + 1e-12)
        return 1.0 - c
    r = (xp - xhat) / (sigma if sigma is not None else 1.0)
    return (r ** 2).sum(1)


class Forecaster(nn.Module):
    def __init__(self, L=4, hidden=(256, 128), dropout=0.1):
        super().__init__()
        d = L * 51 + L + 1
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 51))
        self.net = nn.Sequential(*layers)
        self.L = L

    def forward(self, X, ages, age):
        # X: (n, L, 51) oldest first; ages: (n, L) age of each history frame relative to the reference (ms);
        # age: (n,) reference age of the probe (ms). Predicts a residual on top of the reference frame.
        z = torch.cat([X.flatten(1), torch.log1p(ages), torch.log(age)[:, None]], 1)
        return torch.clamp(X[:, -1] + self.net(z), 0.0, 1.0)


def forecaster_inputs(view, ref, prb, L):
    H = bob_history(view.cap, ref, L)
    X = view.amp[H].astype(np.float32)
    ages = (view.t_ms[ref][:, None] - view.t_ms[H]).astype(np.float32)
    age = (view.t_ms[prb] - view.t_ms[ref]).astype(np.float32)
    return X, ages, age
