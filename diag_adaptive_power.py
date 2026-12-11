"""DIAGNOSTIC (reviewer-style check, not in the paper): detector-ADAPTIVE power matching.
C2 in the paper replaces an impostor's power evidence by that of a RANDOM legitimate pair, which is the same generator
used by capability-aware training. Here the attacker instead picks, per impostor pair, the power evidence that MINIMISES
the detector's score, either (a) from the legitimate pairs of the same capture (feasible-set attack) or (b) from a grid of
consistent received-power changes (dr = dSNR in -9..+9 dB, the attacker controls its transmit power freely).
Single seed-0 models, P_short, 28 captures. Usage: python diag_adaptive_power.py"""
import sys, numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/claude/work')
import run_security as RS
from dfv2 import dataset as DS, data as D, metrics as Mx, attacks as A

torch.set_num_threads(2)
NAMES = ['dfm4', 'dfm4_noaca', 'mlp_ctx_aca', 'mlp_ctx', 'dfm3_csi']
models = {m: [RS.load_model(m, 0)] for m in NAMES}
packs = {(s, d): DS.build_test_file(s, d, 'short', seed=0)[0] for s, d, _ in D.test_files()}
GRID = np.arange(-9, 10, 1.0)  # dB


def tile(d, rows, cand_ctx):
    """impostor rows x candidates -> one big pack; cand_ctx: (K, 3) values for ctx cols 2,3,4 given as functions of ref."""
    K = len(cand_ctx)
    out = {k: np.repeat(d[k][rows], K, 0) for k in ('xr', 'xp', 'ctx', 'y')}
    c = out['ctx']
    snr_ref = c[:, 1].copy()
    dsnr, dr = np.tile(cand_ctx[:, 0], len(rows)), np.tile(cand_ctx[:, 1], len(rows))
    c[:, 2] = snr_ref + dsnr
    c[:, 3] = dr
    c[:, 4] = np.abs(dr)
    return out, K


rows_out = []
rng = np.random.default_rng(0)
for name, obj in models.items():
    res = {'clean': [], 'random': [], 'adapt_pool': [], 'adapt_grid': []}
    for (s, dcm), d in packs.items():
        y = d['y']
        base = RS.score(name, obj, d)
        imp = np.where(y == 1)[0]
        leg = np.where(y == 0)[0]
        res['clean'].append(Mx.auc(y, base))
        # random legit pair (paper's C2)
        dd = A.forge_context(d, rng)
        res['random'].append(Mx.auc(y, RS.score(name, obj, dd)))
        if name == 'dfm3_csi':  # power-blind: unchanged
            res['adapt_pool'].append(res['clean'][-1]); res['adapt_grid'].append(res['clean'][-1]); continue
        # (a) feasible set = legit pairs of this capture (their SNR change and dr)
        pool = np.stack([d['ctx'][leg, 2] - d['ctx'][leg, 1], d['ctx'][leg, 3]], 1)
        pool = np.unique(np.round(pool, 3), axis=0)
        if len(pool) > 96:
            pool = pool[rng.choice(len(pool), 96, replace=False)]
        big, K = tile(d, imp, pool)
        sc = RS.score(name, obj, big).reshape(len(imp), K).min(1)
        s2 = base.copy(); s2[imp] = sc
        res['adapt_pool'].append(Mx.auc(y, s2))
        # (b) free grid, consistent dSNR = dr (ctx scaling: snr/10, dr/3)
        g = np.stack([GRID / 10.0, GRID / 3.0], 1)
        big, K = tile(d, imp, g)
        sc = RS.score(name, obj, big).reshape(len(imp), K).min(1)
        s3 = base.copy(); s3[imp] = sc
        res['adapt_grid'].append(Mx.auc(y, s3))
    r = {k: float(np.mean(v)) for k, v in res.items()}
    r['method'] = name
    rows_out.append(r)
    print(r, flush=True)
pd.DataFrame(rows_out).to_csv('/home/claude/work/res/security/diag_adaptive_power.csv', index=False)
