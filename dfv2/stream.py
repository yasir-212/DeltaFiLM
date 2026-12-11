"""v7: operational continuous authentication on real frame streams.
(1) Session-start calibration: during the first CAL_FRAC of a session every frame of the station is cryptographically
    verified (protected data frames), so the AP scores each verified frame against the previous verified frame and
    sets its per-station acceptance threshold at the (1 - alpha) quantile (deployable: uses no impostor data).
(2) Fresh-mode maintenance with lock-out re-anchoring (Algorithm 3, fresh mode), optionally under a closed-loop
    adaptive power attack: every impostor frame transmits with the received-power change that minimises the score
    against the AP's CURRENT reference (64 legitimate changes of the same stream + a 19-point grid of -9..+9 dB).
(3) Station-level alerting: an alert is raised while at least k of the last W frames that claim the station's address
    were rejected. H1 streams = real interleaved streams; H0 streams = the same streams with impostor frames removed."""
from __future__ import annotations
import numpy as np
import torch
from . import features as F
from .train import rel_tensor
from .closedloop import subset_view

CAL_FRAC = 0.2
GRID = np.arange(-9, 10, 1.0)


class StreamScorer:
    def __init__(self, model, ctx_cols=None):
        self.model, self.ctx_cols = model, ctx_cols

    @torch.no_grad()
    def batch(self, view, r, p, age, ctx_override=None):
        r, p = np.atleast_1d(r), np.atleast_1d(p)
        xr, xp = view.amp[r], view.amp[p]
        c = F.context(view, r, p, np.atleast_1d(age)) if ctx_override is None else ctx_override
        if self.ctx_cols is not None:
            c = c[:, self.ctx_cols]
        return self.model(rel_tensor(torch.from_numpy(xr), torch.from_numpy(xp)), torch.from_numpy(c)).numpy()


def split_index(view):
    t = view.t_ms
    return int(np.searchsorted(t, t[0] + CAL_FRAC * (t[-1] - t[0])))


def calibrate(view, scorer, alpha, upto):
    """Scores of verified (Bob) frames against the previous verified frame within [0, upto)."""
    bob = np.where(~view.cap.is_mal[:upto])[0]
    r, p = bob[:-1], bob[1:]
    s = scorer.batch(view, r, p, view.t_ms[p] - view.t_ms[r])
    return float(np.quantile(s, 1 - alpha)), s


def calibrate_cl(view, scorer, alpha, upto, L_lock, A_max=100.0, iters=40):
    """Self-consistent session-start calibration: during the verified calibration segment the AP replays its OWN
    fresh-mode decision rule (lock-out after L_lock rejections) on the verified frames and picks the smallest threshold
    whose realized rejection rate is at most alpha. Because every calibration frame is legitimate, the reference lag is
    at most L_lock frames, so all needed scores are precomputed and the replay is exact."""
    bob = np.where(~view.cap.is_mal[:upto])[0]
    t = view.t_ms[bob]; n = len(bob)
    Sm = np.full((n, L_lock + 1), np.nan, np.float64)
    for l in range(1, L_lock + 1):
        if n > l:
            Sm[l:, l] = scorer.batch(view, bob[:-l], bob[l:], t[l:] - t[:-l])

    return solve_tau(Sm, t, alpha, L_lock, A_max, iters)


def _replay_rate(Sm, t, tau, L_lock, A_max):
    ref, run, rej, n = 0, 0, 0, len(t)
    for i in range(1, n):
        if Sm[i, i - ref] <= tau:
            ref, run = i, 0
        else:
            rej += 1; run += 1
            if run >= L_lock or t[i] - t[ref] > A_max:
                ref, run = i, 0
    return rej / max(n - 1, 1)


def solve_tau(Sm, t, alpha, L_lock, A_max=100.0, iters=40):
    """Smallest threshold whose Bob-only fresh-mode replay (lag-score matrix Sm) rejects at most a fraction alpha."""
    lo, hi = float(np.nanmin(Sm)) - 1.0, float(np.nanmax(Sm)) + 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _replay_rate(Sm, t, mid, L_lock, A_max) <= alpha:
            hi = mid
        else:
            lo = mid
    return hi, _replay_rate(Sm, t, hi, L_lock, A_max)


def bob_lag_scores(view, scorer, L_lock):
    """Scores of every verified (Bob) frame against the 1..L_lock previous verified frames (whole stream)."""
    bob = np.where(~view.cap.is_mal)[0]; t = view.t_ms[bob]; n = len(bob)
    Sm = np.full((n, L_lock + 1), np.nan, np.float64)
    for l in range(1, L_lock + 1):
        if n > l:
            Sm[l:, l] = scorer.batch(view, bob[:-l], bob[l:], t[l:] - t[:-l])
    return bob, t, Sm


def legit_dr(view):
    bob = np.where(~view.cap.is_mal)[0]
    return np.diff(view.rssi[bob]).astype(np.float64)


def run(view, scorer, tau, L_lock=3, A_max=100.0, start=0, attack=False, rng=None, blind=False, recal=None):
    """Fresh-mode replay from `start`. Returns per-frame arrays for frames > start.
    recal=dict(N, every, alpha, lag=(bob, t, Sm)): online self-consistent recalibration from the station's verified
    (protected) frames -- every `every` verified frames, tau is re-solved on the last N verified frames (past only)."""
    cap, t = view.cap, view.t_ms
    is_mal = cap.is_mal
    if recal is not None:
        rb, rt, rS = recal['lag']; pos = {int(b): k for k, b in enumerate(rb)}; seen = 0
    i0 = start + int(np.where(~is_mal[start:])[0][0])
    ref, rej_run, n_re, n_cap = i0, 0, 0, 0
    n = len(cap)
    rej = np.zeros(n, bool); capd = np.zeros(n, bool); score = np.zeros(n, np.float32)
    if attack and not blind:
        pool = legit_dr(view)
        pool = pool[rng.choice(len(pool), min(64, len(pool)), replace=False)]
        cand = np.concatenate([pool, GRID])
    taus = np.zeros(n, np.float32); ages = np.zeros(n, np.float32)
    for j in range(i0 + 1, n):
        if recal is not None and not is_mal[j]:
            seen += 1
            if seen % recal['every'] == 0:
                k = pos[j]; lo = max(0, k - recal['N'])
                if k - lo >= recal['N'] // 2:
                    tau = solve_tau(rS[lo:k], rt[lo:k], recal['alpha'], L_lock, A_max)[0]
        taus[j] = tau
        age = t[j] - t[ref]; ages[j] = age
        if attack and is_mal[j] and not blind:
            c0 = F.context(view, np.array([ref]), np.array([j]), np.array([age]))
            c = np.repeat(c0, len(cand), 0)
            snr_r = view.snr[ref]
            c[:, 2] = (snr_r + cand) / 10.0
            c[:, 3] = cand / 3.0
            c[:, 4] = np.abs(cand) / 3.0
            s = float(scorer.batch(view, np.repeat(ref, len(cand)), np.repeat(j, len(cand)), np.repeat(age, len(cand)), c).min())
        else:
            s = float(scorer.batch(view, ref, j, age)[0])
        score[j] = s
        a = s <= tau
        rej[j] = not a
        capd[j] = is_mal[ref]
        if a:
            if is_mal[j] and not is_mal[ref]:
                n_cap += 1
            ref, rej_run = j, 0
        else:
            rej_run += 1
            if (rej_run >= L_lock or t[j] - t[ref] > A_max) and not is_mal[j]:
                ref, n_re, rej_run = j, n_re + 1, 0
    m = np.arange(n) > i0
    return dict(t=t[m], mal=is_mal[m], rej=rej[m], cap=capd[m], score=score[m], tau=taus[m], age=ages[m], n_capture=n_cap, n_reanchor=n_re,
                dur_s=(t[-1] - t[i0]) / 1e3)


def bob_only(view):
    return subset_view(view, ~view.cap.is_mal)


def alerts(rej, W, k):
    """Boolean alert state per frame: >= k rejections among the last W frames."""
    c = np.cumsum(rej.astype(int))
    win = c - np.concatenate([np.zeros(W, int), c[:-W]]) if len(c) > W else c
    return win >= k


def block_alerts(rej, b, B, k):
    """Burst-robust monotone alert: the last B*b frames are split into B blocks of b frames; a block is flagged if it
    contains at least one rejection; alert while >= k of the last B blocks are flagged (evaluated at block ends and
    held for the next block). Non-decreasing in every rejection, so Theorem (alerting), part (i), applies."""
    n = len(rej); nb = n // b
    flag = rej[:nb * b].reshape(nb, b).any(1).astype(int)
    c = np.cumsum(flag); cnt = c - np.concatenate([np.zeros(B, int), c[:-B]]) if nb > B else c
    on_blk = cnt >= k
    out = np.zeros(n, bool)
    for i in range(nb):            # alert state decided at the end of block i applies to the frames of block i+1
        if on_blk[i]:
            out[(i + 1) * b:(i + 2) * b] = True
    return out


def alert_stats_from(al, t):
    onsets = int((al[1:] & ~al[:-1]).sum() + (al[0] if len(al) else 0))
    first = float(t[np.argmax(al)] - t[0]) if al.any() else np.nan
    return dict(onsets=onsets, alert_frac=float(al.mean()), first_alert_ms=first)


def alert_stats(res, W, k):
    al = alerts(res['rej'], W, k)
    onsets = int((al[1:] & ~al[:-1]).sum() + (al[0] if len(al) else 0))
    first = float(res['t'][np.argmax(al)] - res['t'][0]) if al.any() else np.nan
    return dict(onsets=onsets, alert_frac=float(al.mean()), first_alert_ms=first)


def conformal(L, alpha):
    n = len(L); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(L)[k - 1])


def run_verified(view, scorer, q, start, alpha, N=500, every=100, attack=False, rng=None, blind=False):
    """Verified-anchored maintenance (v8): the reference of every decision is the most recent frame that passed the
    session's cryptographic integrity check; only a fraction q of the station's frames are protected (every 1/q-th).
    Accepted but unverified frames never become references, so an impostor cannot capture the reference, and the
    reference -- hence every input of the CSI term except the probe -- is independent of the attacker's choices.
    Threshold: conformal (1-alpha) quantile of the scores of verified frames (each against its own reference) during
    the warm-up, re-computed every `every` verified frames on the last N (past only)."""
    cap, t = view.cap, view.t_ms; is_mal = cap.is_mal; n = len(cap)
    bob = np.where(~is_mal)[0]; step = max(1, int(round(1.0 / q)))
    ver = np.zeros(n, bool); ver[bob[::step]] = True
    vidx = np.where(ver)[0]
    pos = np.searchsorted(vidx, np.arange(n)) - 1           # latest verified frame strictly before j
    j = np.arange(n); ok = pos >= 0
    ref = np.where(ok, vidx[np.maximum(pos, 0)], -1)
    age = np.where(ok, t - t[np.maximum(ref, 0)], 0.0)
    score = np.full(n, np.nan, np.float64)
    jj = j[ok]
    score[jj] = scorer.batch(view, ref[jj], jj, age[jj])
    if attack and not blind:
        pool = legit_dr(view); pool = pool[rng.choice(len(pool), min(64, len(pool)), replace=False)]
        cand = np.concatenate([pool, GRID]); nc = len(cand)
        mj = jj[is_mal[jj]]
        if len(mj):
            rr, pp, aa = np.repeat(ref[mj], nc), np.repeat(mj, nc), np.repeat(age[mj], nc)
            c = F.context(view, rr, pp, aa)
            cc = np.tile(cand, len(mj)); c[:, 2] = (view.snr[rr] + cc) / 10.0; c[:, 3] = cc / 3.0; c[:, 4] = np.abs(cc) / 3.0
            score[mj] = scorer.batch(view, rr, pp, aa, c).reshape(len(mj), nc).min(1)
    # thresholds from verified frames only (past only)
    vs = [k for k in vidx if ok[k] and k <= start]
    tau = conformal(score[vs], alpha)
    taus = np.zeros(n, np.float32); seen = 0; hist = list(score[vs][-N:])
    for k in range(start + 1, n):
        taus[k] = tau
        if ver[k] and ok[k]:
            hist.append(score[k]); hist = hist[-N:]; seen += 1
            if seen % every == 0:
                tau = conformal(np.array(hist), alpha)
    m = np.arange(n) > start
    rej = np.zeros(n, bool); rej[m] = score[m] > taus[m]
    return dict(t=t[m], mal=is_mal[m], rej=rej[m], cap=np.zeros(m.sum(), bool), score=score[m].astype(np.float32),
                tau=taus[m], age=age[m].astype(np.float32), n_capture=0, n_reanchor=int(ver[m].sum()),
                dur_s=(t[-1] - t[start]) / 1e3, tau0=float(conformal(score[vs], alpha)))
