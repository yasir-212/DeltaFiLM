"""Common trainer: identical optimiser, budget, early stopping and model-selection rule for every learned model.
Model selection uses validation data from the training captures only (never the test files)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

from . import models as M

torch.set_num_threads(int(__import__("os").environ.get("NTH", "2")))
RATIO_EPS, RATIO_CLIP = 0.1, 10.0


def rel_tensor(xr, xp):
    d = xp - xr
    r = torch.clamp(xp / (xr + RATIO_EPS), 0.0, RATIO_CLIP)
    return torch.stack([xr, xp, d, r], 1)


def _minmax_t(x):
    lo = x.min(1, keepdim=True).values
    hi = x.max(1, keepdim=True).values
    return (x - lo) / (hi - lo + 1e-8)


def to_t(d, idx=None):
    idx = slice(None) if idx is None else idx
    return (torch.from_numpy(d['xr'][idx]), torch.from_numpy(d['xp'][idx]),
            torch.from_numpy(d['ctx'][idx]), torch.from_numpy(d['y'][idx]))


@torch.no_grad()
def predict(model, d, ctx_cols=None, bs=4096):
    model.eval()
    out = []
    n = len(d['y'])
    for i in range(0, n, bs):
        xr, xp, c, _ = to_t(d, slice(i, i + bs))
        if ctx_cols is not None:
            c = c[:, ctx_cols]
        out.append(model(rel_tensor(xr, xp), c).float())
    return torch.cat(out).numpy() if out else np.zeros(0)


def val_score(model, va, ctx_cols):
    """Mean per-file AUC on the validation set."""
    s = predict(model, va, ctx_cols)
    aucs = []
    for f in np.unique(va['file']):
        m = va['file'] == f
        if 0 < va['y'][m].sum() < m.sum():
            aucs.append(roc_auc_score(va['y'][m], s[m]))
    return float(np.mean(aucs))


def forge_rows(ctx, y, scen, rng, p, pools):
    """Capability-aware augmentation (C2, power matching): for a fraction p of impostor rows, replace the probe's
    received-power evidence (SNR_probe, dRSSI, |dRSSI|) by that of a random legitimate pair of the same capture."""
    att = np.where((y == 1) & (rng.random(len(y)) < p))[0]
    for i in att:
        pool = pools.get(int(scen[i]))
        if pool is None or len(pool) == 0:
            continue
        j = pool[rng.integers(len(pool))]
        ctx[i, 2] = ctx[i, 1] + (pools['ctx'][j, 2] - pools['ctx'][j, 1])
        ctx[i, 3] = pools['ctx'][j, 3]
        ctx[i, 4] = pools['ctx'][j, 4]
    return ctx


@torch.no_grad()
def forge_rows_worst(model, xr, xp, ctx, y, scen, rng, p, pools, ctx_cols, K=8):
    """Adversarial capability-aware augmentation: each selected impostor row receives, among K candidate
    legitimate power-evidence vectors of the same capture, the one that the CURRENT model scores as most legitimate."""
    att = np.where((y == 1) & (rng.random(len(y)) < p))[0]
    att = np.array([i for i in att if pools.get(int(scen[i])) is not None and len(pools[int(scen[i])])])
    if len(att) == 0:
        return ctx
    J = np.stack([pools[int(scen[i])][rng.integers(len(pools[int(scen[i])]), size=K)] for i in att])  # (a, K)
    C = np.repeat(ctx[att][:, None], K, 1).copy()                                                     # (a, K, 5)
    P = pools['ctx'][J]                                                                               # (a, K, 5)
    C[..., 2] = C[..., 1] + (P[..., 2] - P[..., 1])
    C[..., 3] = P[..., 3]
    C[..., 4] = P[..., 4]
    was = model.training
    model.eval()
    rel = rel_tensor(xr[att], xp[att]).repeat_interleave(K, 0)
    cc = torch.from_numpy(C.reshape(-1, 5))
    if ctx_cols is not None:
        cc = cc[:, ctx_cols]
    sc = model(rel, cc).reshape(len(att), K).numpy()
    if was:
        model.train()
    best = sc.argmin(1)
    ctx[att] = C[np.arange(len(att)), best]
    return ctx


def forged_copy(d, seed=0):
    """Evaluation copy of a pack with every impostor row's power evidence forged (per capture/file)."""
    rng = np.random.default_rng(seed)
    d = {k: v.copy() for k, v in d.items()}
    key = d['file']
    for f in np.unique(key):
        m = key == f
        leg = np.where(m & (d['y'] == 0))[0]
        att = np.where(m & (d['y'] == 1))[0]
        if len(leg) == 0:
            continue
        pick = leg[rng.integers(len(leg), size=len(att))]
        d['ctx'][att, 2] = d['ctx'][att, 1] + (d['ctx'][pick, 2] - d['ctx'][pick, 1])
        d['ctx'][att, 3] = d['ctx'][pick, 3]
        d['ctx'][att, 4] = d['ctx'][pick, 4]
    return d


@torch.no_grad()
def adaptive_scores(model, d, ctx_cols=None, K=64, seed=0, grid=True):
    """Detector-ADAPTIVE power matching: every impostor row gets the power evidence (SNR change, dr, |dr|) that
    MINIMISES this detector's score, chosen from (a) up to K legitimate pairs of the same capture and (b) a grid of
    consistent changes dr = dSNR in -9..+9 dB.  Returns the attacked score vector."""
    model.eval()
    rng = np.random.default_rng(seed)
    s = predict(model, d, ctx_cols).copy()
    for f in np.unique(d['file']):
        m = d['file'] == f
        leg = np.where(m & (d['y'] == 0))[0]
        att = np.where(m & (d['y'] == 1))[0]
        if len(leg) == 0 or len(att) == 0:
            continue
        pick = leg if len(leg) <= K else leg[rng.choice(len(leg), K, replace=False)]
        cand = np.stack([d['ctx'][pick, 2] - d['ctx'][pick, 1], d['ctx'][pick, 3], d['ctx'][pick, 4]], 1)
        if grid:
            g = np.arange(-9, 10, 1.0)
            cand = np.concatenate([cand, np.stack([g / 10.0, g / 3.0, np.abs(g) / 3.0], 1)], 0).astype(np.float32)
        nc = len(cand)
        if hasattr(model, 'parts'):  # certified model: only phi depends on the evidence
            xr, xp, c, _ = to_t(d, att)
            if ctx_cols is not None:
                c = c[:, ctx_cols]
            n = c[:, 0:2]
            E = torch.from_numpy(np.repeat(cand[None], len(att), 0).reshape(-1, 3)).float()
            N = n.repeat_interleave(nc, 0)
            if hasattr(model.csi, 'feat'):
                f = model.csi.feat(rel_tensor(xr, xp), n)
                s_c = model.csi.head(f).squeeze(-1).numpy()
                Fp = model.fproj(f).repeat_interleave(nc, 0) if getattr(model, 'rich', 0) else None
                phi = model.phi_from(Fp, E, N).numpy()
            else:
                s_c = model.csi(rel_tensor(xr, xp), n).numpy()
                phi = torch.nn.functional.softplus(model.ev(torch.cat([E, N], 1)).squeeze(-1)).numpy()
            s[att] = s_c + phi.reshape(len(att), nc).min(1)
            continue
        big = {k: np.repeat(d[k][att], nc, 0) for k in ('xr', 'xp', 'ctx', 'y')}
        c = big['ctx']
        cc = np.tile(cand, (len(att), 1))
        c[:, 2] = c[:, 1] + cc[:, 0]
        c[:, 3] = cc[:, 1]
        c[:, 4] = cc[:, 2]
        s[att] = predict(model, big, ctx_cols).reshape(len(att), nc).min(1)
    return s


def per_file_auc(d, s):
    aucs = []
    for f in np.unique(d['file']):
        m = d['file'] == f
        if 0 < d['y'][m].sum() < m.sum():
            aucs.append(roc_auc_score(d['y'][m], s[m]))
    return float(np.mean(aucs))


def cert_parts(model, d, ctx_cols, bs=8192):
    model.eval(); sc, ph = [], []
    with torch.no_grad():
        for i in range(0, len(d['y']), bs):
            xr, xp, c, _ = to_t(d, np.arange(i, min(i + bs, len(d['y']))))
            if ctx_cols is not None:
                c = c[:, ctx_cols]
            a, b = model.parts(rel_tensor(xr, xp), c)
            sc.append(a.numpy()); ph.append(b.numpy())
    return np.concatenate(sc), np.concatenate(ph)


def cert_floor_auc(model, d, ctx_cols):
    """Mean per-file certified AUC floor (Corollary 1): impostor CSI term vs legitimate full score."""
    sc, ph = cert_parts(model, d, ctx_cols)
    S = sc + ph; out = []
    for f in np.unique(d['file']):
        m = d['file'] == f; y = d['y'][m]
        I, L = sc[m][y == 1], np.sort(S[m][y == 0])
        if len(I) == 0 or len(L) == 0:
            continue
        gt = np.searchsorted(L, I, side='left').sum(); ge = np.searchsorted(L, I, side='right').sum()
        out.append(0.5 * (gt + ge) / (len(I) * len(L)))
    return float(np.mean(out))


def fit(name, model_kw, tr, va, *, ctx_cols=None, loss='bce', lr=1e-3, wd=1e-4, epochs=40, patience=6,
        bs=256, seed=0, noise=0.0, margin=1.0, verbose=False, max_steps_per_epoch=None, forge_p=0.0,
        robust_select=False, forge_worst=0, aux_csi=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if ctx_cols is not None:
        model_kw = {**model_kw, 'cdim': len(ctx_cols)} if name in ('deltafilm', 'mlp', 'certfilm', 'certmlp') else model_kw
    model = M.build(name, **model_kw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y = tr['y']
    pw = torch.tensor((y == 0).sum() / max(1, (y == 1).sum()), dtype=torch.float32)
    best, best_state, bad, hist = -1, None, 0, []
    rng = np.random.default_rng(seed)
    n = len(y)
    t0 = time.time()
    pools = None
    if forge_p > 0:
        pools = {int(sc): np.where((tr['scen'] == sc) & (y == 0))[0] for sc in np.unique(tr['scen'])}
        pools['ctx'] = tr['ctx']
    va_forged = forged_copy(va) if robust_select is True else None
    va_sub = None
    if robust_select == 'adaptive':  # fixed subsample (<= 3000 pairs per file) for the adaptive selection criterion
        r_ = np.random.default_rng(12345)
        keep = np.concatenate([r_.permutation(np.where(va['file'] == f)[0])[:3000] for f in np.unique(va['file'])])
        va_sub = {k: v[np.sort(keep)] for k, v in va.items()}
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        if max_steps_per_epoch:
            perm = perm[:max_steps_per_epoch * bs]
        tot = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            xr, xp, c, yy = to_t(tr, idx)
            if forge_p > 0 and forge_worst:
                c = torch.from_numpy(forge_rows_worst(model, xr, xp, tr['ctx'][idx].copy(), tr['y'][idx], tr['scen'][idx],
                                                      rng, forge_p, pools, ctx_cols, K=forge_worst))
            elif forge_p > 0:
                c = torch.from_numpy(forge_rows(tr['ctx'][idx].copy(), tr['y'][idx], tr['scen'][idx], rng, forge_p, pools))
            if ctx_cols is not None:
                c = c[:, ctx_cols]
            if noise > 0:
                xr = _minmax_t(xr + noise * torch.randn_like(xr))
                xp = _minmax_t(xp + noise * torch.randn_like(xp))
            if aux_csi > 0 and hasattr(model, 'parts'):  # certified models: also train the CSI term as a detector
                s_c, phi = model.parts(rel_tensor(xr, xp), c)
                logit = s_c + phi
            else:
                logit = model(rel_tensor(xr, xp), c)
            if loss == 'bce':
                l = Fn.binary_cross_entropy_with_logits(logit, yy, pos_weight=pw)
                if aux_csi > 0 and hasattr(model, 'parts'):
                    l = l + aux_csi * Fn.binary_cross_entropy_with_logits(s_c, yy, pos_weight=pw)
            elif loss == 'contrastive':  # Keras-style contrastive on sigmoid output (CNN-Siamese original)
                p = torch.sigmoid(logit)
                l = ((1 - yy) * p ** 2 + yy * torch.clamp(margin - p, min=0) ** 2).mean()
            else:
                raise ValueError(loss)
            opt.zero_grad()
            l.backward()
            opt.step()
            tot += float(l.detach()) * len(idx)
        sched.step()
        v = val_score(model, va, ctx_cols)
        if robust_select == 'adaptive':  # mean of clean and detector-adaptive power-matched validation AUC
            v = 0.5 * (v + per_file_auc(va_sub, adaptive_scores(model, va_sub, ctx_cols, K=16)))
        elif robust_select == 'cert':  # certified models: mean of clean AUC and certified AUC floor (exact, no search)
            v = 0.5 * (v + cert_floor_auc(model, va, ctx_cols))
        elif robust_select:  # select on the mean of clean and power-forged validation AUC
            v = 0.5 * (v + val_score(model, va_forged, ctx_cols))
        hist.append((ep, tot / len(perm), v))
        if verbose:
            print(f'  ep{ep:02d} loss={tot / len(perm):.4f} val={v:.4f} ({time.time() - t0:.0f}s)', flush=True)
        if v > best + 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(best_val=best, epochs=len(hist), hist=hist, params=M.n_params(model),
                       seconds=time.time() - t0)
