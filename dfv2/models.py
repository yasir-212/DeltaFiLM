"""DeltaFiLM-v2 and re-implemented learned baselines. All models output a single attack logit.

Input convention for every neural model: rel (B,4,51) = [ref, probe, probe-ref, ratio], ctx (B,C).
Baselines only use the channels their original design uses (ref and probe amplitudes).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_SC = 51


class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.f1 = nn.Linear(c, max(1, c // r))
        self.f2 = nn.Linear(max(1, c // r), c)

    def forward(self, x):
        s = torch.sigmoid(self.f2(F.relu(self.f1(x.mean(-1)))))
        return x * s.unsqueeze(-1)


class DSConv(nn.Module):
    def __init__(self, cin, cout, k, se=True, standard=False):
        super().__init__()
        if standard:
            self.dw = nn.Identity()
            self.pw = nn.Conv1d(cin, cout, k, padding=k // 2, bias=False)
        else:
            self.dw = nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin, bias=False)
            self.pw = nn.Conv1d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm1d(cout)
        self.se = SE(cout) if se else nn.Identity()
        self.res = cin == cout

    def forward(self, x):
        y = self.se(F.relu(self.bn(self.pw(self.dw(x)))))
        return y + x if self.res else y


class GatedFiLM(nn.Module):
    """f' = f + alpha * (gamma(c) * f + beta(c)); alpha initialised to 0 (identity at start).

    v3.1 fix: the output layer is initialised with small random weights (std 0.01), NOT zeros.
    With alpha = 0 AND a zero output layer, dL/dalpha = <dL/df', gamma*f+beta> = 0 and the output-layer
    gradient is scaled by alpha = 0, so neither ever moves and the layer stays the identity forever
    (this deadlock silently disabled FiLM in all checkpoints trained before v3.1). `legacy_zero_init=True`
    reproduces the old behaviour for the 'FiLM disabled' ablation only.
    """

    def __init__(self, dim, cdim, hidden=16, legacy_zero_init=False):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cdim, hidden), nn.ReLU(), nn.Linear(hidden, 2 * dim))
        if legacy_zero_init:
            nn.init.zeros_(self.net[-1].weight)
        else:
            nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, f, c):
        g, b = self.net(c).chunk(2, dim=-1)
        return f + self.alpha * (g * f + b)


class DeltaFiLMv2(nn.Module):
    """Shared DSConv encoder -> [|e_r-e_p|, e_r*e_p]; relational branch on [delta, ratio];
    gated FiLM conditioned on reception-state context; MLP head.

    ctx_mode: 'film' | 'concat' | 'none'.   rel_mode: 'full' | 'none' | 'no_ratio' | 'no_delta'.
    emb_mode: 'diffprod' | 'diff' (distance-only comparison, for the structural ablation).
    """

    def __init__(self, cdim=4, filters=(16, 32), kernels=(7, 5), reduce=12, emb=32,
                 rel_filters=(8, 16), rel_kernels=(5, 3), head=24, dropout=0.3,
                 ctx_mode='film', rel_mode='full', emb_mode='diffprod', standard_conv=False, dense=0,
                 film_hidden=None, film_legacy=False):
        super().__init__()
        self.ctx_mode, self.rel_mode, self.emb_mode = ctx_mode, rel_mode, emb_mode
        blocks, c = [], 1
        for f, k in zip(filters, kernels):
            blocks.append(DSConv(c, f, k, standard=standard_conv))
            c = f
        self.enc = nn.Sequential(*blocks)
        self.red = nn.Conv1d(c, reduce, 1, bias=False)
        self.proj = nn.Linear(reduce * N_SC, emb)
        self.drop = nn.Dropout(dropout)
        sdim = emb + reduce
        fdim = sdim * (2 if emb_mode == 'diffprod' else 1)
        if rel_mode != 'none':
            rb, c = [], 2
            for f, k in zip(rel_filters, rel_kernels):
                rb.append(DSConv(c, f, k, standard=standard_conv))
                c = f
            self.rel = nn.Sequential(*rb)
            fdim += c
        else:
            self.rel = None
        if dense:  # dense pair branch on [x_i, x_j, x_j - x_i] (position-specific subcarrier evidence)
            self.dense = nn.Sequential(nn.Linear(3 * N_SC, dense), nn.BatchNorm1d(dense), nn.ReLU(), nn.Dropout(0.2),
                                       nn.Linear(dense, dense // 2), nn.ReLU())
            fdim += dense // 2
        else:
            self.dense = None
        self.fbn = nn.BatchNorm1d(fdim)
        if ctx_mode == 'film':
            self.film = GatedFiLM(fdim, cdim, hidden=film_hidden or 16, legacy_zero_init=film_legacy)
            hin = fdim
        elif ctx_mode == 'split':  # FiLM on nuisance state (first 3 ctx: age, SNR_ref, SNR_probe) + evidence path
            self.film = GatedFiLM(fdim, 3, hidden=film_hidden or 32, legacy_zero_init=film_legacy)
            self.cnet = nn.Sequential(nn.Linear(cdim, 16), nn.ReLU())
            hin = fdim + 16
        elif ctx_mode == 'both':  # FiLM modulation of CSI features + direct evidence path into the head
            self.film = GatedFiLM(fdim, cdim, hidden=film_hidden or 32, legacy_zero_init=film_legacy)
            self.cnet = nn.Sequential(nn.Linear(cdim, 16), nn.ReLU())
            hin = fdim + 16
        elif ctx_mode == 'concat':
            self.film = None
            hin = fdim + cdim
        else:
            self.film = None
            hin = fdim
        self.head = nn.Sequential(nn.Linear(hin, head), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head, 1))

    def embed(self, x):
        h = F.relu(self.red(self.enc(x)))
        e = F.relu(self.proj(h.flatten(1)))
        return torch.cat([self.drop(e), h.mean(-1)], 1)

    def forward(self, rel, ctx):
        return self.head(self.feat(rel, ctx)).squeeze(-1)

    def feat(self, rel, ctx):
        er, ep = self.embed(rel[:, 0:1]), self.embed(rel[:, 1:2])
        parts = [torch.abs(er - ep)]
        if self.emb_mode == 'diffprod':
            parts.append(er * ep)
        if self.rel is not None:
            r = rel[:, 2:4].clone()
            if self.rel_mode == 'no_ratio':
                r[:, 1] = 0
            elif self.rel_mode == 'no_delta':
                r[:, 0] = 0
            parts.append(self.rel(r).mean(-1))
        if self.dense is not None:
            parts.append(self.dense(rel[:, :3].flatten(1)))
        f = self.fbn(torch.cat(parts, 1))
        if self.ctx_mode == 'film':
            f = self.film(f, ctx)
        elif self.ctx_mode == 'both':
            f = torch.cat([self.film(f, ctx), self.cnet(ctx)], 1)
        elif self.ctx_mode == 'split':
            f = torch.cat([self.film(f, ctx[:, :3]), self.cnet(ctx)], 1)
        elif self.ctx_mode == 'concat':
            f = torch.cat([f, ctx], 1)
        return f


class MonotoneOut(nn.Module):
    """logit = softplus(a) * BN(d) + b : the attack score is non-decreasing in the embedding distance, as intended
    by the Siamese design. (An unconstrained Linear(1,1) can start with a negative slope, which makes early gradients
    shrink impostor distances and wrecks the embedding; observed val AUC ~0.54 without this constraint.)"""

    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(1)
        self.a = nn.Parameter(torch.tensor(0.5))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, d):
        return (F.softplus(self.a) * self.bn(d) + self.b).squeeze(-1)


class CNNSiamese(nn.Module):
    """Guo et al., IEEE TIFS 2025: shared 2x Conv1D(k=7) -> dense embedding; Euclidean distance -> BN -> logistic."""

    def __init__(self, channels=(32, 64), embed=32, **_):
        super().__init__()
        c1, c2 = channels
        self.c1 = nn.Conv1d(1, c1, 7, padding=3)
        self.b1 = nn.BatchNorm1d(c1)
        self.c2 = nn.Conv1d(c1, c2, 7, padding=3)
        self.b2 = nn.BatchNorm1d(c2)
        self.fc = nn.Linear(c2 * N_SC, embed)
        self.out = MonotoneOut()

    def emb(self, x):
        x = self.b1(F.relu(self.c1(x)))
        x = self.b2(F.relu(self.c2(x)))
        return F.relu(self.fc(x.flatten(1)))

    def distance(self, rel):
        a, b = self.emb(rel[:, 0:1]), self.emb(rel[:, 1:2])
        return torch.sqrt(((a - b) ** 2).sum(1, keepdim=True).clamp_min(1e-7))

    def forward(self, rel, ctx=None):
        return self.out(self.distance(rel))


class FCNSiamese(nn.Module):
    """FCN (Wang et al. 2017) Siamese as used for mobile Wi-Fi PLA (Zhang et al., IEEE TWC 2025):
    3x(Conv-BN-ReLU) 128/256/128, k=8/5/3, GAP; Euclidean -> BN -> logistic."""

    def __init__(self, channels=(128, 256, 128), kernels=(8, 5, 3), **_):
        super().__init__()
        layers, c = [], 1
        for f, k in zip(channels, kernels):
            layers += [nn.Conv1d(c, f, k, padding='same'), nn.BatchNorm1d(f), nn.ReLU()]
            c = f
        self.net = nn.Sequential(*layers)
        self.out = MonotoneOut()

    def distance(self, rel):
        a, b = self.net(rel[:, 0:1]).mean(-1), self.net(rel[:, 1:2]).mean(-1)
        return torch.sqrt(((a - b) ** 2).sum(1, keepdim=True).clamp_min(1e-7))

    def forward(self, rel, ctx=None):
        return self.out(self.distance(rel))


class LiteNPNet(nn.Module):
    """Model-driven learned NP test (Guo, Zhang, Hong, Tomasin, IEEE TIFS 2026):
    T = h_p^T A h_p + h_r^T B h_p + h_r^T C h_r, with B, C low-rank (latent L). Amplitude adaptation."""

    def __init__(self, latent=8, **_):
        super().__init__()
        self.A = nn.Linear(N_SC, N_SC, bias=False)
        self.Bi = nn.Linear(N_SC, latent, bias=False)
        self.Bo = nn.Linear(latent, N_SC, bias=False)
        self.Ci = nn.Linear(N_SC, latent, bias=False)
        self.Co = nn.Linear(latent, N_SC, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, rel, ctx=None):
        hr, hp = rel[:, 0], rel[:, 1]
        t = (hp * self.A(hp)).sum(1) + (hr * self.Bo(self.Bi(hp))).sum(1) + (hr * self.Co(self.Ci(hr))).sum(1)
        return t + self.bias


class PairMLP(nn.Module):
    """Generic learned comparator: MLP on [ref, probe, probe-ref] (+ optional context)."""

    def __init__(self, cdim=4, hidden=(128, 64), use_ctx=False, dropout=0.2, **_):
        super().__init__()
        self.use_ctx = use_ctx
        d = 3 * N_SC + (cdim if use_ctx else 0)
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, rel, ctx=None):
        x = rel[:, :3].flatten(1)
        if self.use_ctx:
            x = torch.cat([x, ctx], 1)
        return self.net(x).squeeze(-1)


class CertDeltaFiLM(nn.Module):
    """Certified evidence fusion (v4).
    score = s_C(x_i, x_j; n) + phi(e, n),  phi = softplus(h(e, n)) >= 0
    n = attacker-independent nuisance state [log age, SNR_ref] (ctx cols 0, 1): FiLM-conditions the CSI comparator.
    e = attacker-controllable power evidence [SNR_probe - SNR_ref, dr, |dr|] (from ctx cols 1..4).
    Because phi >= 0 and only e is attacker-controlled, no manipulation of e can push an impostor's score below its
    CSI term s_C, which yields the detection floor of Theorem 2 in the paper."""

    def __init__(self, cdim=5, ev_hidden=16, rich=0, csi_ctx='film', **kw):
        super().__init__()
        kw = {k: v for k, v in kw.items() if k not in ('ctx_mode',)}
        # csi_ctx (v7 ablation): how the attacker-independent state n^I enters the certified CSI term:
        #   'film' (default, gated FiLM), 'concat' (late concatenation before the head), 'none' (no state)
        self.csi = DeltaFiLMv2(cdim=2, ctx_mode=csi_ctx, film_hidden=32, **kw)
        self.rich = rich  # >0: phi also sees a rich-dim projection of the CSI features (phi stays >= 0)
        if rich:
            self.fproj = nn.Sequential(nn.Linear(self.csi.head[0].in_features, rich), nn.ReLU())
        self.ev = nn.Sequential(nn.Linear(5 + rich, ev_hidden), nn.ReLU(), nn.Linear(ev_hidden, ev_hidden), nn.ReLU(),
                                nn.Linear(ev_hidden, 1))

    @staticmethod
    def split(ctx):
        n = ctx[:, 0:2]
        e = torch.stack([ctx[:, 2] - ctx[:, 1], ctx[:, 3], ctx[:, 4]], 1)
        return n, e

    def parts(self, rel, ctx):
        n, e = self.split(ctx)
        f = self.csi.feat(rel, n)
        s_c = self.csi.head(f).squeeze(-1)
        z = [e, n] + ([self.fproj(f)] if self.rich else [])
        phi = F.softplus(self.ev(torch.cat(z, 1)).squeeze(-1))
        return s_c, phi

    def phi_from(self, f_proj_or_none, e, n):
        z = [e, n] + ([f_proj_or_none] if self.rich else [])
        return F.softplus(self.ev(torch.cat(z, 1)).squeeze(-1))

    def forward(self, rel, ctx):
        s_c, phi = self.parts(rel, ctx)
        return s_c + phi


class CertMLP(nn.Module):
    """Certified fusion with a pair-MLP CSI term: s_C = MLP([x_i, x_j, x_j - x_i, n]) and phi >= 0 as in CertDeltaFiLM."""

    def __init__(self, cdim=5, ev_hidden=16, hidden=(256, 256, 128), **kw):
        super().__init__()
        self.csi = PairMLP(use_ctx=True, cdim=2, hidden=list(hidden))
        self.ev = nn.Sequential(nn.Linear(5, ev_hidden), nn.ReLU(), nn.Linear(ev_hidden, ev_hidden), nn.ReLU(),
                                nn.Linear(ev_hidden, 1))
    split = staticmethod(CertDeltaFiLM.split)

    def parts(self, rel, ctx):
        n, e = self.split(ctx)
        s_c = self.csi(rel, n)
        phi = F.softplus(self.ev(torch.cat([e, n], 1)).squeeze(-1))
        return s_c, phi

    def forward(self, rel, ctx):
        s_c, phi = self.parts(rel, ctx)
        return s_c + phi



class MonoDeltaFiLM(nn.Module):
    """v21 baseline (review P1-1): fusion that is MONOTONE non-decreasing in the attacker-controlled evidence.
    S = v^T relu(C relu(A f + B n + W e_l + b1) + b2) + b3 with W, C, v >= 0 (softplus parametrisation), where
    f = FiLM(CSI | n) is the CSI feature of DeltaFiLM-C. e_l is the evidence e = [dSNR, dr, |dr|] (lift=3) or the
    lifted [dSNR, dr, |dr|, -dSNR, -dr] (lift=5), which lets a monotone network represent V-shaped evidence.
    Monotone in e_l by construction, so S(x, n, e) >= S(x, n, e_lo) whenever e_l >= e_lo coordinatewise: a certificate
    at the corner e_lo of the evidence box (one forward pass), in the spirit of certified monotonic networks."""

    def __init__(self, cdim=5, lift=3, h1=32, h2=16, **kw):
        super().__init__()
        kw = {k: v for k, v in kw.items() if k not in ('ctx_mode',)}
        self.csi = DeltaFiLMv2(cdim=2, ctx_mode='film', film_hidden=32, **kw)
        fd = self.csi.head[0].in_features
        self.lift = lift
        self.A = nn.Linear(fd, h1)
        self.B = nn.Linear(2, h1, bias=False)
        self.W = nn.Parameter(torch.randn(h1, lift) * 0.3 - 1.0)
        self.C = nn.Parameter(torch.randn(h2, h1) * 0.3 - 3.4)
        self.b2 = nn.Parameter(torch.zeros(h2))
        self.v = nn.Parameter(torch.randn(h2) * 0.3 - 1.5)
        self.b3 = nn.Parameter(torch.zeros(1))
        self.drop = nn.Dropout(0.3)

    split = staticmethod(CertDeltaFiLM.split)

    def lift_e(self, e):
        return e if self.lift == 3 else torch.cat([e, -e[:, 0:2]], 1)

    def score_lifted(self, rel, n, el):
        f = self.csi.feat(rel, n)
        z1 = self.drop(F.relu(self.A(f) + self.B(n) + el @ F.softplus(self.W).T))
        z2 = F.relu(z1 @ F.softplus(self.C).T + self.b2)
        return z2 @ F.softplus(self.v) + self.b3

    def forward(self, rel, ctx):
        n, e = self.split(ctx)
        return self.score_lifted(rel, n, self.lift_e(e))


REGISTRY = {'certmlp': CertMLP, 'certfilm': CertDeltaFiLM, 'monofilm': MonoDeltaFiLM, 'deltafilm': DeltaFiLMv2, 'cnn': CNNSiamese, 'fcn': FCNSiamese, 'litenp': LiteNPNet, 'mlp': PairMLP}


def build(name, **kw):
    return REGISTRY[name](**kw)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
