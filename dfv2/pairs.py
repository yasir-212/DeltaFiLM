"""Pair-construction protocols.

legacy_consecutive  : the source benchmark protocol (consecutive frames in the merged stream, label = MAC
                      change). Kept only to quantify its timing confound.
gap_matched         : proposed reference-probe protocol. The reference is always a frame from the
                      legitimate transmitter (Bob); the probe is any later frame. Label = probe is from
                      Mallory. Pairs are subsampled per reference-age bin so that legitimate and attack pairs
                      have IDENTICAL reference-age histograms; a timing-only detector is then at chance level.
surrogate_pairs     : attacker-agnostic training pairs from Bob-only frames (long-lag surrogates) whose
                      exposed reference-age context is resampled from the legitimate age distribution, so
                      that age carries no label information during training either.
"""
from __future__ import annotations

import numpy as np

from .data import Capture


def legacy_consecutive(cap: Capture):
    n = len(cap) - 1
    ref = np.arange(n)
    prb = ref + 1
    lab = (cap.is_mal[ref] != cap.is_mal[prb]).astype(np.int8)
    gap = (cap.t_us[prb] - cap.t_us[ref]) / 1e3
    return dict(ref=ref, prb=prb, y=lab, gap_ms=gap, age_ms=gap.copy())


def _candidates(cap: Capture, gmin, gmax, K, probe_mask=None, ref_mask=None):
    """All (Bob ref i, probe j) with i<j, gap in [gmin,gmax] ms, up to K most recent eligible refs."""
    t = cap.t_us / 1e3
    bob = np.where(~cap.is_mal if ref_mask is None else (~cap.is_mal & ref_mask))[0]
    probes = np.arange(len(cap)) if probe_mask is None else np.where(probe_mask)[0]
    R, P = [], []
    pos = np.searchsorted(bob, probes)  # bob[pos-1] < j
    for j, p in zip(probes, pos):
        lo = max(0, p - K)
        cand = bob[lo:p]
        cand = cand[cand != j]
        if cand.size == 0:
            continue
        g = t[j] - t[cand]
        ok = (g >= gmin) & (g <= gmax)
        R.append(cand[ok])
        P.append(np.full(ok.sum(), j))
    if not R:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(R), np.concatenate(P)


def gap_matched(cap: Capture, gmin=5.0, gmax=100.0, K=12, bin_ms=1.0, seed=0, ratio=1.0,
                probe_mask=None, ref_mask=None, max_per_class=None):
    """Reference-age-matched reference/probe pairs. ratio = legit:attack count per bin (1 -> balanced)."""
    rng = np.random.default_rng(seed)
    ref, prb = _candidates(cap, gmin, gmax, K, probe_mask, ref_mask)
    if ref.size == 0:
        return dict(ref=ref, prb=prb, y=np.zeros(0, np.int8), gap_ms=np.zeros(0), age_ms=np.zeros(0))
    y = cap.is_mal[prb].astype(np.int8)
    gap = (cap.t_us[prb] - cap.t_us[ref]) / 1e3
    b = np.floor((gap - gmin) / bin_ms).astype(int)
    keep = []
    for k in np.unique(b):
        iL = np.where((b == k) & (y == 0))[0]
        iA = np.where((b == k) & (y == 1))[0]
        nA = min(len(iA), int(len(iL) / ratio))
        nL = int(round(nA * ratio))
        if nA == 0:
            continue
        keep.append(rng.choice(iL, nL, replace=False))
        keep.append(rng.choice(iA, nA, replace=False))
    keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
    if max_per_class is not None:
        sel = []
        for c in (0, 1):
            ic = keep[y[keep] == c]
            if len(ic) > max_per_class:
                ic = np.sort(rng.choice(ic, max_per_class, replace=False))
            sel.append(ic)
        keep = np.sort(np.concatenate(sel))
    return dict(ref=ref[keep], prb=prb[keep], y=y[keep], gap_ms=gap[keep], age_ms=gap[keep].copy())


def legit_pairs(cap: Capture, gmin=5.0, gmax=100.0, K=12, mask=None):
    """All Bob->Bob reference/probe pairs with age in range (for calibration/positives)."""
    pm = ~cap.is_mal if mask is None else (~cap.is_mal & mask)
    ref, prb = _candidates(cap, gmin, gmax, K, probe_mask=pm, ref_mask=mask)
    gap = (cap.t_us[prb] - cap.t_us[ref]) / 1e3
    return dict(ref=ref, prb=prb, y=np.zeros(len(ref), np.int8), gap_ms=gap, age_ms=gap.copy())


def surrogate_pairs(cap: Capture, n, lag_ms=(1000.0, 5000.0), age_pool=None, seed=0, mask=None):
    """Bob->Bob pairs separated by lag_ms (channel-decorrelation surrogate for an impostor).
    The exposed context age is drawn from age_pool (legitimate ages) so age is label-independent."""
    rng = np.random.default_rng(seed)
    t = cap.t_us / 1e3
    bob = np.where(~cap.is_mal if mask is None else (~cap.is_mal & mask))[0]
    i = rng.choice(bob, size=4 * n, replace=True)
    lag = rng.uniform(*lag_ms, size=4 * n)
    jpos = np.searchsorted(t[bob], t[i] + lag)
    ok = jpos < len(bob)
    i, jpos, lag = i[ok], jpos[ok], lag[ok]
    j = bob[jpos]
    sign = rng.random(len(i)) < 0.5  # both temporal orders
    ref = np.where(sign, i, j)
    prb = np.where(sign, j, i)
    ref, prb = ref[:n], prb[:n]
    gap = np.abs(t[prb] - t[ref])
    age = rng.choice(age_pool, size=len(ref), replace=True) if age_pool is not None else gap
    return dict(ref=ref, prb=prb, y=np.ones(len(ref), np.int8), gap_ms=gap, age_ms=age)


def time_block_mask(cap: Capture, frac_lo, frac_hi, guard_s=1.0):
    """Mask for frames whose time lies in [frac_lo, frac_hi] of the capture span, shrunk by a guard."""
    t = (cap.t_us - cap.t_us[0]) / 1e6
    T = t[-1]
    lo, hi = frac_lo * T, frac_hi * T
    if frac_lo > 0:
        lo += guard_s / 2
    if frac_hi < 1:
        hi -= guard_s / 2
    return (t >= lo) & (t <= hi)


def concat(*ds):
    ks = ds[0].keys()
    return {k: np.concatenate([d[k] for d in ds]) for k in ks}


def history_matched(cap: Capture, gmin=5.0, gmax=15.0, K=12, bin_ms=1.0, hbin_ms=2.0, hmax=40.0, seed=0, ratio=1.0,
                    probe_mask=None, ref_mask=None):
    """Reference-age AND reference-history matched pairs (triplets r2 -> r -> probe).
    r2 is the trusted Bob frame immediately preceding the reference r. Pairs are matched jointly on the reference age
    (bin_ms bins) and the history gap t_r - t_r2 (hbin_ms bins, gap <= hmax), so neither timing variable carries label
    information; the CSI of r2 then informs the detector only about the current legitimate channel drift."""
    rng = np.random.default_rng(seed)
    ref, prb = _candidates(cap, gmin, gmax, K, probe_mask, ref_mask)
    bob = np.where(~cap.is_mal if ref_mask is None else (~cap.is_mal & ref_mask))[0]
    pos = np.searchsorted(bob, ref)
    ok = pos >= 1
    ref, prb, pos = ref[ok], prb[ok], pos[ok]
    r2 = bob[pos - 1]
    t = cap.t_us / 1e3
    gap = t[prb] - t[ref]
    hg = t[ref] - t[r2]
    ok = (hg > 0) & (hg <= hmax)
    ref, prb, r2, gap, hg = ref[ok], prb[ok], r2[ok], gap[ok], hg[ok]
    y = cap.is_mal[prb].astype(np.int8)
    b = np.floor((gap - gmin) / bin_ms).astype(int) * 1000 + np.floor(hg / hbin_ms).astype(int)
    keep = []
    for k in np.unique(b):
        iL = np.where((b == k) & (y == 0))[0]
        iA = np.where((b == k) & (y == 1))[0]
        nA = min(len(iA), int(len(iL) / ratio))
        nL = int(round(nA * ratio))
        if nA == 0:
            continue
        keep.append(rng.choice(iL, nL, replace=False))
        keep.append(rng.choice(iA, nA, replace=False))
    keep = np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
    return dict(ref=ref[keep], prb=prb[keep], ref2=r2[keep], y=y[keep], gap_ms=gap[keep], age_ms=gap[keep].copy(),
                hgap_ms=hg[keep])
