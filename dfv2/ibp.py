"""v26 (round-3 review P2-1/P2-4): interval bound propagation (IBP, Gowal et al. 2019) for DeltaFiLM (DeltaFiLMv2,
ctx_mode='split') over a box of power evidence. The CSI input x and the AP-measured state n = [log age, SNR_ref] are
fixed points; only the attacker-controlled context columns are intervals:
    ctx[:, 2] = SNR_probe/10 = ctx[:, 1] + e1,   ctx[:, 3] = e2 = dr/3,   ctx[:, 4] = e3 = |dr|/3,
with e in the box [e_lo, e_hi] (the coordinatewise bounding box of the evidence set E). The returned lower bound is
a valid certified lower score for every e in the box, hence for every e in E (Theorem 1 / Proposition 1(i))."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _lin(lo, hi, layer):
    c, r = (lo + hi) / 2, (hi - lo) / 2
    c2 = F.linear(c, layer.weight, layer.bias)
    r2 = F.linear(r, layer.weight.abs())
    return c2 - r2, c2 + r2


def ctx_box(ctx, e_lo, e_hi):
    """ctx: (N,5) point context; e_lo, e_hi: (N,3) evidence box -> (lo, hi) context intervals."""
    lo, hi = ctx.clone(), ctx.clone()
    lo[:, 2] = ctx[:, 1] + e_lo[:, 0]; hi[:, 2] = ctx[:, 1] + e_hi[:, 0]
    lo[:, 3:5] = e_lo[:, 1:3]; hi[:, 3:5] = e_hi[:, 1:3]
    return lo, hi


def deltafilm_bounds(model, rel, ctx, e_lo, e_hi, dropout_mask=None):
    """Lower and upper score bounds of a DeltaFiLMv2('split') model over the evidence box. Uses the model's current
    train/eval mode for the CSI features (BatchNorm); head dropout is skipped (eval semantics) unless a mask is given."""
    assert model.ctx_mode == 'split'
    clo, chi = ctx_box(ctx, e_lo, e_hi)
    f = None
    # CSI features: a point (no attacker control)
    er, ep = model.embed(rel[:, 0:1]), model.embed(rel[:, 1:2])
    parts = [torch.abs(er - ep)]
    if model.emb_mode == 'diffprod':
        parts.append(er * ep)
    if model.rel is not None:
        parts.append(model.rel(rel[:, 2:4]).mean(-1))
    if model.dense is not None:
        parts.append(model.dense(rel[:, :3].flatten(1)))
    f = model.fbn(torch.cat(parts, 1))
    # gated FiLM on the first three context columns
    fm = model.film
    l1, h1 = _lin(clo[:, :3], chi[:, :3], fm.net[0])
    l1, h1 = F.relu(l1), F.relu(h1)
    l2, h2 = _lin(l1, h1, fm.net[2])
    gl, bl = l2.chunk(2, dim=-1); gh, bh = h2.chunk(2, dim=-1)
    gf_lo = torch.minimum(gl * f, gh * f); gf_hi = torch.maximum(gl * f, gh * f)
    t_lo, t_hi = gf_lo + bl, gf_hi + bh
    a = fm.alpha
    m_lo = torch.where(a >= 0, a * t_lo, a * t_hi); m_hi = torch.where(a >= 0, a * t_hi, a * t_lo)
    fl, fh = f + m_lo, f + m_hi
    # evidence path
    cl, ch = _lin(clo, chi, model.cnet[0]); cl, ch = F.relu(cl), F.relu(ch)
    zl, zh = torch.cat([fl, cl], 1), torch.cat([fh, ch], 1)
    # head
    zl, zh = _lin(zl, zh, model.head[0]); zl, zh = F.relu(zl), F.relu(zh)
    if dropout_mask is not None:
        zl, zh = zl * dropout_mask, zh * dropout_mask
    ol, oh = _lin(zl, zh, model.head[3])
    return ol.squeeze(-1), oh.squeeze(-1)


@torch.no_grad()
def check_sound(model, rel, ctx, e_lo, e_hi, n_samples=64, seed=0):
    """Monte Carlo soundness check: sampled evidence in the box never scores below the IBP lower bound."""
    g = torch.Generator().manual_seed(seed)
    lo, _ = deltafilm_bounds(model, rel, ctx, e_lo, e_hi)
    worst = torch.full_like(lo, float('inf'))
    for _ in range(n_samples):
        u = torch.rand(e_lo.shape, generator=g)
        e = e_lo + u * (e_hi - e_lo)
        c = ctx.clone(); c[:, 2] = ctx[:, 1] + e[:, 0]; c[:, 3:5] = e[:, 1:3]
        worst = torch.minimum(worst, model(rel, c))
    return float((worst - lo).min())


# ---------------------------------------------------------------------------------------------------------------
# Full IBP over the joint set {x' : ||x' - x||_inf <= eps, x' in [0,1]} x E-box (both CSI frames and evidence).
# Every quantity is a triple (p, lo, hi): the nominal point and its interval. BatchNorm uses the batch statistics of
# the nominal point in train mode (Gowal et al. 2019) and the running statistics in eval mode. Dropout is skipped
# (eval semantics), so the bounds certify the deployed (eval-mode) network.
# ---------------------------------------------------------------------------------------------------------------
from .train import RATIO_EPS, RATIO_CLIP


def _aff(t, fn, fn_abs):
    p, lo, hi = t
    c, r = (lo + hi) / 2, (hi - lo) / 2
    c2, r2 = fn(c), fn_abs(r)
    return fn(p), c2 - r2, c2 + r2


def _linear(t, layer):
    return _aff(t, lambda z: F.linear(z, layer.weight, layer.bias), lambda z: F.linear(z, layer.weight.abs()))


def _conv(t, conv):
    kw = dict(stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups)
    return _aff(t, lambda z: F.conv1d(z, conv.weight, conv.bias, **kw), lambda z: F.conv1d(z, conv.weight.abs(), None, **kw))


def _bn(t, bn):
    p = t[0]
    if bn.training:
        dims = (0, 2) if p.dim() == 3 else (0,)
        mean, var = p.mean(dims), p.var(dims, unbiased=False)
    else:
        mean, var = bn.running_mean, bn.running_var
    sc = bn.weight / torch.sqrt(var + bn.eps); sh = bn.bias - mean * sc
    shp = (1, -1, 1) if p.dim() == 3 else (1, -1)
    sc, sh = sc.view(shp), sh.view(shp)
    return _aff(t, lambda z: z * sc + sh, lambda z: z * sc.abs())


def _mono(t, fn):
    return tuple(fn(z) for z in t)


def _mul_pos(a, b):  # both non-negative
    return a[0] * b[0], a[1] * b[1], a[2] * b[2]


def _cat(ts, dim):
    return tuple(torch.cat([t[i] for t in ts], dim) for i in range(3))


def _se(t, se):
    s = _mono(t, lambda z: z.mean(-1))
    s = _mono(_linear(s, se.f1), F.relu)
    s = _mono(_linear(s, se.f2), torch.sigmoid)
    s = _mono(s, lambda z: z.unsqueeze(-1))
    return _mul_pos(t, s)


def _dsconv(t, m):
    if not isinstance(m.dw, nn.Identity):
        t = _conv(t, m.dw)
    t = _conv(t, m.pw)
    t = _mono(_bn(t, m.bn), F.relu)
    y = _se(t, m.se) if not isinstance(m.se, nn.Identity) else t
    return tuple(a + b for a, b in zip(y, t)) if m.res else y


def _embed(t, model):
    for blk in model.enc:
        t = _dsconv(t, blk)
    h = _mono(_conv(t, model.red), F.relu)
    e = _mono(_linear(_mono(h, lambda z: z.flatten(1)), model.proj), F.relu)
    return _cat([e, _mono(h, lambda z: z.mean(-1))], 1)


def _absdiff(a, b):
    p = torch.abs(a[0] - b[0])
    lo, hi = a[1] - b[2], a[2] - b[1]
    alo = torch.where(lo >= 0, lo, torch.where(hi <= 0, -hi, torch.zeros_like(lo)))
    ahi = torch.maximum(lo.abs(), hi.abs())
    return p, alo, ahi


def joint_bounds(model, xr, xp, ctx, eps, e_lo, e_hi):
    """(nominal score, lower, upper) of a DeltaFiLMv2('split') model over x' in the l_inf ball of radius eps around
    both frames (clipped to [0,1]) and evidence in [e_lo, e_hi]. eps = 0 reduces to deltafilm_bounds."""
    assert model.ctx_mode == 'split' and model.emb_mode == 'diffprod'
    R = (xr, (xr - eps).clamp(0, 1), (xr + eps).clamp(0, 1))
    P = (xp, (xp - eps).clamp(0, 1), (xp + eps).clamp(0, 1))
    D = (xp - xr, P[1] - R[2], P[2] - R[1])
    Q = (torch.clamp(xp / (xr + RATIO_EPS), 0, RATIO_CLIP), torch.clamp(P[1] / (R[2] + RATIO_EPS), 0, RATIO_CLIP),
         torch.clamp(P[2] / (R[1] + RATIO_EPS), 0, RATIO_CLIP))
    er = _embed(_mono(R, lambda z: z.unsqueeze(1)), model)
    ep = _embed(_mono(P, lambda z: z.unsqueeze(1)), model)
    parts = [_absdiff(er, ep), _mul_pos(er, ep)]
    if model.rel is not None:
        t = _cat([_mono(D, lambda z: z.unsqueeze(1)), _mono(Q, lambda z: z.unsqueeze(1))], 1)
        for blk in model.rel:
            t = _dsconv(t, blk)
        parts.append(_mono(t, lambda z: z.mean(-1)))
    if model.dense is not None:
        t = _cat([R, P, D], 1)
        t = _mono(_bn(_linear(t, model.dense[0]), model.dense[1]), F.relu)
        t = _mono(_linear(t, model.dense[4]), F.relu)
        parts.append(t)
    f = _bn(_cat(parts, 1), model.fbn)
    # context: point ctx, interval on attacker-controlled columns
    clo, chi = ctx_box(ctx, e_lo, e_hi)
    C = (ctx, clo, chi)
    fm = model.film
    g = _linear(_mono(_linear(_mono(C, lambda z: z[:, :3]), fm.net[0]), F.relu), fm.net[2])
    gam = tuple(z.chunk(2, dim=-1)[0] for z in g); bet = tuple(z.chunk(2, dim=-1)[1] for z in g)
    # gamma * f with both intervals (general sign): min/max over the four corner products
    cands = torch.stack([gam[1] * f[1], gam[1] * f[2], gam[2] * f[1], gam[2] * f[2]])
    gf = (gam[0] * f[0], cands.min(0).values, cands.max(0).values)
    tt = (gf[0] + bet[0], gf[1] + bet[1], gf[2] + bet[2])
    a = fm.alpha
    mod = (a * tt[0], torch.where(a >= 0, a * tt[1], a * tt[2]), torch.where(a >= 0, a * tt[2], a * tt[1]))
    ff = (f[0] + mod[0], f[1] + mod[1], f[2] + mod[2])
    cc = _mono(_linear(C, model.cnet[0]), F.relu)
    z = _cat([ff, cc], 1)
    z = _mono(_linear(z, model.head[0]), F.relu)
    o = _linear(z, model.head[3])
    return tuple(v.squeeze(-1) for v in o)


@torch.no_grad()
def check_joint(model, xr, xp, ctx, eps, e_lo, e_hi, n_samples=32, seed=0):
    from .train import rel_tensor
    g = torch.Generator().manual_seed(seed)
    p, lo, hi = joint_bounds(model, xr, xp, ctx, eps, e_lo, e_hi)
    wmin = torch.full_like(lo, float('inf')); wmax = torch.full_like(lo, -float('inf'))
    for k in range(n_samples):
        sgn = lambda s: (torch.randint(0, 2, s, generator=g) * 2 - 1).float() if k % 2 else (torch.rand(s, generator=g) * 2 - 1)
        xr2 = (xr + eps * sgn(xr.shape)).clamp(0, 1); xp2 = (xp + eps * sgn(xp.shape)).clamp(0, 1)
        u = torch.rand(e_lo.shape, generator=g); e = e_lo + u * (e_hi - e_lo)
        c = ctx.clone(); c[:, 2] = ctx[:, 1] + e[:, 0]; c[:, 3:5] = e[:, 1:3]
        s = model(rel_tensor(xr2, xp2), c)
        wmin = torch.minimum(wmin, s); wmax = torch.maximum(wmax, s)
    return float((wmin - lo).min()), float((hi - wmax).min())
