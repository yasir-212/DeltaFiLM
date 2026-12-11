"""Closed-loop continuous authentication with reference maintenance, replayed on the real interleaved
Bob/Mallory frame streams of the test captures.

The receiver starts from a cryptographically established reference (first Bob frame). Every later frame is
scored against the current reference with the CURRENT reference age as context, accepted if score <= tau_acc.
Policies
  oracle   : reference = most recent true Bob frame (genie; upper bound, labels used).
  naive    : reference := every accepted frame.
  guarded  : reference := frame only if score <= tau_upd (stricter, high-confidence); after an update, if the next
             R frames are all rejected the update is rolled back; if the reference becomes older than A_max the
             receiver re-anchors on the next frame that passes an upper-layer cryptographic check (emulated with
             ground truth, counted as a cost).
Metrics: FAR (Bob frames rejected), PD (Mallory frames rejected), captures (reference set to a Mallory frame),
capture probability per Mallory frame, re-anchors per second, fraction of time spent with a captured reference.
"""
from __future__ import annotations

import numpy as np
import torch

from . import features as F
from .train import rel_tensor


class Scorer:
    def __init__(self, model=None, ctx_cols=None, kind='model'):
        self.model, self.ctx_cols, self.kind = model, ctx_cols, kind

    @torch.no_grad()
    def __call__(self, view, r, p, age):
        r, p = np.atleast_1d(r), np.atleast_1d(p)
        xr, xp = view.amp[r], view.amp[p]
        if self.kind == 'pearson':
            a, b = xr - xr.mean(1, keepdims=True), xp - xp.mean(1, keepdims=True)
            return 1 - (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
        c = F.context(view, r, p, np.atleast_1d(age))
        if self.ctx_cols is not None:
            c = c[:, self.ctx_cols]
        return self.model(rel_tensor(torch.from_numpy(xr), torch.from_numpy(xp)), torch.from_numpy(c)).numpy()


def simulate(view, scorer, tau_acc, tau_upd=None, policy='guarded', R=3, A_max=100.0, k_confirm=2, L_lock=5):
    cap = view.cap
    t = view.t_ms
    is_mal = cap.is_mal
    i0 = int(np.where(~is_mal)[0][0])
    ref, prev_ref = i0, i0
    since_update, rej_run = 10 ** 9, 0
    acc = np.zeros(len(cap), bool)
    captured = np.zeros(len(cap), bool)
    n_capture, n_reanchor = 0, 0
    last_bob = i0
    cand, n_ok = None, 0
    for j in range(i0 + 1, len(cap)):
        if policy == 'oracle':
            ref = last_bob
        age = t[j] - t[ref]
        s = float(scorer(view, ref, j, age)[0])
        a = s <= (tau_acc(age) if callable(tau_acc) else tau_acc)
        acc[j] = a
        captured[j] = is_mal[ref]
        if policy == 'naive' and a:
            if is_mal[j] and not is_mal[ref]:
                n_capture += 1
            ref = j
        elif policy == 'guarded':
            if a and s <= (tau_upd(age) if callable(tau_upd) else tau_upd):
                if is_mal[j] and not is_mal[ref]:
                    n_capture += 1
                prev_ref, ref, since_update, rej_run = ref, j, 0, 0
            else:
                since_update += 1
                rej_run = rej_run + 1 if not a else 0
                if since_update <= R and rej_run >= R:  # sudden rejection burst right after an update -> roll back
                    ref, rej_run = prev_ref, 0
                elif t[j] - t[ref] > A_max and not is_mal[j]:  # stale reference: crypto re-anchor on a Bob frame
                    ref, n_reanchor, rej_run = j, n_reanchor + 1, 0
        elif policy == 'confirm':
            # a candidate becomes the reference only after the next k frames are accepted against the reference
            # AND consistent with the candidate itself (multi-frame confirmation window)
            if cand is not None:
                ac = t[j] - t[cand]
                ok = a and float(scorer(view, cand, j, ac)[0]) <= (tau_acc(ac) if callable(tau_acc) else tau_acc)
                n_ok = n_ok + 1 if ok else 0
                if not ok:
                    cand = None
                elif n_ok >= k_confirm:
                    if is_mal[cand] and not is_mal[ref]:
                        n_capture += 1
                    ref, cand = cand, None
            if cand is None and a and j != ref:
                cand, n_ok = j, 0
            if t[j] - t[ref] > A_max and not is_mal[j] and cand is None:
                ref, n_reanchor = j, n_reanchor + 1
        elif policy == 'lock':
            # naive-fresh updating with a lock-out: every accepted frame becomes the reference (freshest reference),
            # and L_lock consecutive rejections or a stale reference trigger cryptographic re-anchoring (v6)
            if a:
                if is_mal[j] and not is_mal[ref]:
                    n_capture += 1
                ref, rej_run = j, 0
            else:
                rej_run += 1
                if (rej_run >= L_lock or t[j] - t[ref] > A_max) and not is_mal[j]:
                    ref, n_reanchor, rej_run = j, n_reanchor + 1, 0
        elif policy == 'aware':
            # age-aware guarded policy: age-dependent accept AND update thresholds, rollback of an update followed by
            # an immediate rejection burst, and a lock-out detector that re-anchors cryptographically after L_lock
            # consecutive rejections (bounds the duration of any reference capture)
            tu = tau_upd(age) if callable(tau_upd) else tau_upd
            if a and s <= tu:
                if is_mal[j] and not is_mal[ref]:
                    n_capture += 1
                prev_ref, ref, since_update, rej_run = ref, j, 0, 0
            else:
                since_update += 1
                rej_run = rej_run + 1 if not a else 0
                if since_update <= R and rej_run >= R:
                    ref, rej_run = prev_ref, 0
                elif rej_run >= L_lock or t[j] - t[ref] > A_max:
                    # re-anchor on the next frame that passes the (emulated) cryptographic check
                    if not is_mal[j]:
                        ref, n_reanchor, rej_run, since_update = j, n_reanchor + 1, 0, 0
        if not is_mal[j]:
            last_bob = j
    m = np.arange(len(cap)) > i0
    dur_s = (t[-1] - t[i0]) / 1e3
    return dict(FAR=float((~acc[m & ~is_mal]).mean()), PD=float((~acc[m & is_mal]).mean()),
                captures=n_capture, p_capture=n_capture / max(1, int((m & is_mal).sum())),
                reanchor_per_s=n_reanchor / dur_s, frac_captured=float(captured[m].mean()),
                n_bob=int((m & ~is_mal).sum()), n_mal=int((m & is_mal).sum()))


class AgeThreshold:
    """Age-dependent threshold tau(a): (1-far) quantile of legitimate VALIDATION scores within each age bin."""

    def __init__(self, scores, ages, far, edges=(5, 15, 25, 35, 50, 75, 100.01)):
        self.edges = np.array(edges)
        self.t = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ages >= lo) & (ages < hi)
            self.t.append(float(np.quantile(scores[m], 1 - far, method='higher')))

    def __call__(self, age):
        k = int(np.clip(np.searchsorted(self.edges, age, side='right') - 1, 0, len(self.t) - 1))
        return self.t[k]


def subset_view(view, mask):
    """PacketView restricted to frames in mask (e.g., a validation time block)."""
    from .data import Capture
    from .features import PacketView
    c = view.cap
    idx = np.where(mask)[0]
    sub = Capture(c.name, c.is_mal[idx], c.t_us[idx], c.csi[idx], c.rssi[idx], c.noise[idx],
                  {k: v[idx] for k, v in c.fields.items()})
    return PacketView(sub)
