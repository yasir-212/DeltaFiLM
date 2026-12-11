"""Training-free / closed-form detectors. Larger score = more likely attack."""
from __future__ import annotations

import numpy as np


def pearson(d):
    a = d['xr'] - d['xr'].mean(1, keepdims=True)
    b = d['xp'] - d['xp'].mean(1, keepdims=True)
    return 1 - (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def euclid(d):
    """Unweighted NP / GLRT statistic under i.i.d. Gaussian channel change."""
    return ((d['xp'] - d['xr']) ** 2).sum(1)


class WhitenedNP:
    """NP statistic with per-subcarrier variances of legitimate change estimated on training legit pairs.
    age_bins=None -> one variance profile; otherwise an age-adaptive profile (classical age-conditioned control)."""

    def __init__(self, age_bins=None):
        self.age_bins = age_bins

    def fit(self, tr):
        m = tr['y'] == 0
        dx = (tr['xp'] - tr['xr'])[m]
        if self.age_bins is None:
            self.var = dx.var(0) + 1e-6
        else:
            b = np.digitize(tr['age'][m], self.age_bins)
            self.var = {k: dx[b == k].var(0) + 1e-6 for k in np.unique(b)}
            self.glob = dx.var(0) + 1e-6
        return self

    def score(self, d):
        dx2 = (d['xp'] - d['xr']) ** 2
        if self.age_bins is None:
            return (dx2 / self.var).sum(1)
        b = np.digitize(d['age'], self.age_bins)
        out = np.empty(len(dx2))
        for k in np.unique(b):
            v = self.var.get(k, self.glob)
            out[b == k] = (dx2[b == k] / v).sum(1) - np.log(v).sum() * 0  # NP statistic; log-det constant per bin
            # per-bin standardisation so that thresholds are comparable across ages
            out[b == k] = (out[b == k] - len(v)) / np.sqrt(2 * len(v))
        return out
