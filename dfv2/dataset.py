"""Training / validation / test set construction.

Training data come ONLY from the training captures (duplicates of test files excluded). Each training capture
is split in time: the first 75% of its span is used for training, the last 25% for validation, with a 1 s guard
so no frame (and no channel realisation within ~1 s) is shared between the two.

Regimes
  AW (attacker-aware):   real Mallory frames from the S2-S4 training captures, reference-age-matched pairs.
                         S1's training capture has no Mallory frames, so S1 is a cross-environment attacker test.
  AG (attacker-agnostic):Bob-only frames from all four training captures. Impostor surrogates are Bob frames
                         separated by 1-5 s (receiver displacement); their exposed reference age is resampled
                         from the legitimate age distribution so age carries no label information.
"""
from __future__ import annotations

import numpy as np

from . import data as D
from . import features as F
from . import pairs as P

AGE_MIN, AGE_MAX, K_REF = 5.0, 100.0, 12


def _pack(view, pr, scen, fname):
    r, p = pr['ref'], pr['prb']
    return dict(xr=view.amp[r], xp=view.amp[p], ctx=F.context(view, r, p, pr['age_ms']),
                y=pr['y'].astype(np.float32), age=pr['age_ms'].astype(np.float32),
                gap=pr['gap_ms'].astype(np.float32), scen=np.full(len(r), scen, np.int8),
                file=np.array([fname] * len(r)), ref=r, prb=p,
                hc=F.handcrafted(view, r, p, pr['age_ms']) if len(r) else np.zeros((0, 21), np.float32))


def cat(ds):
    ds = [d for d in ds if len(d['y'])]
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}


def build_train_val(regime='AW', seed=0, ratio=2.0, lag_ms=(1000.0, 5000.0), scenarios=(1, 2, 3, 4),
                    val_scenarios=None, max_pos_per_capture=12000):
    tr, va_real, va_sur = [], [], []
    for s, cap in D.train_captures(scenarios):
        v = F.PacketView(cap)
        mtr = P.time_block_mask(cap, 0.0, 0.75)
        mva = P.time_block_mask(cap, 0.75, 1.0)
        has_mal = cap.is_mal.sum() > 50
        if has_mal:
            pr = P.gap_matched(cap, AGE_MIN, AGE_MAX, K_REF, seed=seed, ratio=1.0, probe_mask=mva, ref_mask=mva)
            va_real.append(_pack(v, pr, s, cap.name))
        if regime in ('AW', 'HY'):
            if has_mal:
                pr = P.gap_matched(cap, AGE_MIN, AGE_MAX, K_REF, seed=seed, ratio=ratio, probe_mask=mtr, ref_mask=mtr)
                tr.append(_pack(v, pr, s, cap.name))
        if regime in ('AG', 'HY'):
            pos = P.legit_pairs(cap, AGE_MIN, AGE_MAX, K_REF, mask=mtr)
            rng = np.random.default_rng(seed + s)
            if len(pos['y']) > max_pos_per_capture:
                k = np.sort(rng.choice(len(pos['y']), max_pos_per_capture, replace=False))
                pos = {kk: vv[k] for kk, vv in pos.items()}
            neg = P.surrogate_pairs(cap, len(pos['y']), lag_ms, age_pool=pos['age_ms'], seed=seed + s, mask=mtr)
            tr.append(_pack(v, P.concat(pos, neg), s, cap.name))
        # surrogate validation (attacker-agnostic model selection)
        posv = P.legit_pairs(cap, AGE_MIN, AGE_MAX, K_REF, mask=mva)
        rng = np.random.default_rng(seed + 100 + s)
        if len(posv['y']) > 3000:
            k = np.sort(rng.choice(len(posv['y']), 3000, replace=False))
            posv = {kk: vv[k] for kk, vv in posv.items()}
        negv = P.surrogate_pairs(cap, len(posv['y']), lag_ms, age_pool=posv['age_ms'], seed=seed + 200 + s, mask=mva)
        va_sur.append(_pack(v, P.concat(posv, negv), s, cap.name))
    return cat(tr), cat(va_real), cat(va_sur)


def build_test_file(s, d, protocol='short', seed=0, **kw):
    """protocol: 'short' = age-matched [5,15) ms; 'mixed' = age-matched [5,100] ms; 'legacy' = consecutive;
    'wide' = age-matched [5,400] ms with K=40 (for the aging curve)."""
    cap = D.test_capture(s, d)
    v = F.PacketView(cap)
    if protocol == 'short':
        pr = P.gap_matched(cap, 5.0, 15.0, K_REF, seed=seed, **kw)
    elif protocol == 'mixed':
        pr = P.gap_matched(cap, AGE_MIN, AGE_MAX, K_REF, seed=seed, **kw)
    elif protocol == 'wide':
        pr = P.gap_matched(cap, 5.0, 400.0, 40, seed=seed, **kw)
    elif protocol == 'legacy':
        pr = P.legacy_consecutive(cap)
    else:
        raise ValueError(protocol)
    return _pack(v, pr, s, cap.name), v
