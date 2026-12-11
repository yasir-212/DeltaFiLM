"""v10 operational model (v9 + anchor-first maintenance and a per-decision certified flag): mixed protected / unprotected traffic, two maintenance modes, fade-gated block alert.

Traffic. Each frame of the legitimate station (Bob) is protected (passes the session's integrity check) independently
with probability q (seeded per stream); impostor frames are unprotected. PLA decides every UNPROTECTED frame that claims
the station's address (Bob's unprotected frames and every impostor frame); protected frames are verified by
cryptography, renew the reference, and feed calibration and the fade gate.
Maintenance:
  anchored : reference = latest protected frame (attacker-independent; Theorem 3).
  chain    : reference = latest protected frame or later PLA-accepted unprotected frame; every protected frame re-anchors
             (an accepted impostor frame can be a reference only until the next protected frame).
  anchorfirst : decide against the latest protected frame whenever it is within A_op (certified decision, Theorem 3);
             otherwise against the chain reference (bounded decision, Proposition 2); accepted frames extend the chain.
Age envelope A_op = 20 ms (fixed in v8): a decision whose reference is older is not taken by PLA (fallback).
Calibration (causal): pool = scores of protected frames against the previous protected frame (both verified, hence
attacker-independent); warm-up = first N0 = 150 protected frames; threshold tau = conformal (1-alpha) quantile, fade
threshold tau_f = conformal (1-beta) quantile (beta = 0.1); both re-computed every 50 protected frames on the last 300.
Alert: the station's frames are cut into blocks of 10; a block is flagged if it contains a PLA rejection of an
unprotected frame and no protected frame whose anchor-to-anchor score exceeds tau_f (a verified sign of a fade);
alert while >= k_b of the last 10 blocks are flagged. 'plain' = the v8 rule without the gate (reported for comparison).
"""
import numpy as np
from dfv2 import stream as S, features as F

ALPHA, BETA, N0, EVERY, NPOOL, A_OP, LMAX = 0.01, 0.10, 150, 50, 300, 20.0, 16


def conformal(x, a):
    return S.conformal(np.asarray(x, np.float64), a)


def protect_mask(view, q, seed):
    rng = np.random.default_rng(seed)
    bob = ~view.cap.is_mal
    return bob & (rng.random(len(bob)) < q)


class LagScores:
    """scores of probe p against reference p - l (frame index of the given view), l = 1..LMAX, precomputed in batch;
    'att' = per-frame adaptive power forgery (min over the 83 C2* candidates) for impostor probes."""

    def __init__(self, view, scorer, attack=False, rng=None, blind=False):
        n = len(view.cap); t = view.t_ms; self.n = n
        self.S = np.full((n, LMAX + 1), np.nan, np.float64)
        for l in range(1, LMAX + 1):
            if n > l:
                r, p = np.arange(n - l), np.arange(l, n)
                self.S[l:, l] = scorer.batch(view, r, p, t[p] - t[r])
        self.attack = attack and not blind; self.cache = {}
        if self.attack:
            pool = S.legit_dr(view); pool = pool[rng.choice(len(pool), min(64, len(pool)), replace=False)]
            self.cand = np.concatenate([pool, S.GRID])
        self.scorer, self.view = scorer, view

    def att(self, r, p):
        """adaptive power forgery of impostor probe p against reference r (min over the 83 C2* candidates)."""
        key = (r, p)
        if key not in self.cache:
            view, t, nc = self.view, self.view.t_ms, len(self.cand)
            rr, pp = np.full(nc, r), np.full(nc, p); aa = t[pp] - t[rr]
            c = F.context(view, rr, pp, aa); cc = self.cand
            c[:, 2] = (view.snr[rr] + cc) / 10.0; c[:, 3] = cc / 3.0; c[:, 4] = np.abs(cc) / 3.0
            self.cache[key] = float(self.scorer.batch(view, rr, pp, aa, c).min())
        return self.cache[key]

    def get(self, r, p, att):
        if att and self.attack:
            return self.att(r, p)
        l = p - r
        if 1 <= l <= LMAX:
            return self.S[p, l]
        return float(self.scorer.batch(self.view, np.array([r]), np.array([p]), np.array([self.view.t_ms[p] - self.view.t_ms[r]]))[0])


def replay(t, mal, prot, get, mode, attack=False):
    """Sequential replay of one station. t: ms; mal: impostor flag; prot: protected flag; get(r, p, att) -> score.
    Returns per-frame arrays after the warm-up."""
    n = len(t)
    pidx = np.where(prot)[0]
    if len(pidx) < N0 + 10:
        return None
    start = pidx[N0 - 1]
    pool = []
    for a, b in zip(pidx[:N0 - 1], pidx[1:N0]):
        pool.append(get(a, b, False))
    tau, tauf = conformal(pool, ALPHA), conformal(pool, BETA)
    anchor = start; ref = start; chain_bad = False
    dec = np.zeros(n, bool); rej = np.zeros(n, bool); fb = np.zeros(n, bool); fade = np.zeros(n, bool)
    capd = np.zeros(n, bool); cert = np.zeros(n, bool); score = np.full(n, np.nan); age = np.full(n, np.nan); taus = np.full(n, np.nan)
    nprot = 0
    for j in range(start + 1, n):
        taus[j] = tau
        if prot[j]:
            s_aa = get(anchor, j, False)                    # anchor-to-anchor (verified pair)
            fade[j] = (t[j] - t[anchor] <= A_OP) and (s_aa > tauf)
            pool.append(s_aa); pool = pool[-NPOOL:]; nprot += 1
            if nprot % EVERY == 0:
                tau, tauf = conformal(pool, ALPHA), conformal(pool, BETA)
            anchor = ref = j; chain_bad = False
            continue
        if mode == 'anchored':
            r = anchor
        elif mode == 'anchorfirst':
            r = anchor if t[j] - t[anchor] <= A_OP else ref
        else:
            r = ref
        age[j] = t[j] - t[r]
        if age[j] > A_OP:
            fb[j] = True
            continue
        dec[j] = True; cert[j] = (r == anchor)
        score[j] = get(r, j, attack and mal[j])
        capd[j] = chain_bad and r != anchor
        if score[j] > tau:
            rej[j] = True
        elif mode in ('chain', 'anchorfirst'):
            if r == anchor:
                ref = j; chain_bad = bool(mal[j])
            else:
                ref = j; chain_bad = chain_bad or bool(mal[j])
    m = np.arange(n) > start
    return dict(t=t[m], mal=mal[m], prot=prot[m], dec=dec[m], rej=rej[m], fb=fb[m], fade=fade[m], cap=capd[m], cert=cert[m],
                score=score[m].astype(np.float32), age=age[m].astype(np.float32), tau=taus[m].astype(np.float32),
                dur_s=float((t[-1] - t[start]) / 1e3))


def blocks(x, b=10):
    nb = len(x['t']) // b
    rj = (x['rej'][:nb * b]).reshape(nb, b).any(1)
    fd = (x['fade'][:nb * b]).reshape(nb, b).any(1)
    return rj, fd


def alert(x, k, gated=True, b=10, B=10):
    rj, fd = blocks(x, b)
    flag = (rj & ~fd) if gated else rj
    c = np.cumsum(flag.astype(int)); nb = len(flag)
    cnt = c - np.concatenate([np.zeros(B, int), c[:-B]]) if nb > B else c
    on_blk = cnt >= k
    out = np.zeros(len(x['t']), bool)
    for i in range(nb):
        if on_blk[i]:
            out[(i + 1) * b:(i + 2) * b] = True
    return out, float(flag.mean()) if nb else 0.0


def onsets(al):
    return int((al[1:] & ~al[:-1]).sum() + (al[0] if len(al) else 0))
