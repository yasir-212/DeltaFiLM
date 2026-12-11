"""v9: certificate over a CONTINUOUS age envelope via interval bound propagation (IBP).
For a fixed probe CSI x the CSI term s^C depends on the age only through the FiLM state n = [log clip(a,5,100), SNR_ref/10].
For an age cell [a_lo, a_hi] we propagate the interval of log a through FiLM (Linear-ReLU-Linear), the FiLM affine map
f' = f + kappa*(gamma*f + beta) (f fixed), and the head (Linear-ReLU-Linear); the result is a sound lower bound of
min_{a in cell} s^C. The ensemble lower bound is the mean of the per-seed lower bounds (sound for the mean score).
The envelope [5, A] is covered by cells of width W ms, so the bound holds for every real-valued age in [5, A]
(ages below 5 ms are clipped to 5 by design).
Modes:
  timing  : recorded probe (D = 0): deterministic certificate per pair.
  joint   : over-the-air power steps D in {0..-15} dB x R noise draws (as noisefloor_v8) with the continuous-age bound;
            Clopper-Pearson / Markov sample certificate and capture-bootstrap population bound.
Output res/security/sigattack/cert_ibp_v9.json"""
import sys, os, json, time
import numpy as np, torch
from scipy.stats import beta
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '2')))
import run_sec_v4 as R
from sigattack_v7 import noisy_amp, OUT
from eqfar_loco_v8 import conformal_thr, ALPHAS
from dfv2 import dataset as DS, data as D
from dfv2.train import rel_tensor
from noisefloor_v8 import pre_film, cp_lower, DGRID, ETA1, DELTA
NR = int(os.environ.get('NR', '128'))
A_ENV = float(os.environ.get('AENV', '20'))
W = float(os.environ.get('CELL', '1.0'))
ONLY = os.environ.get('ONLY')
SAVE = os.environ.get('SAVE')   # v26: also write the per-pair lower bounds (recompute_tables_v26.py)


def weights(m):
    c = m.csi; fl = c.film
    W1, b1 = fl.net[0].weight.detach(), fl.net[0].bias.detach()
    W2, b2 = fl.net[2].weight.detach(), fl.net[2].bias.detach()
    W3, b3 = c.head[0].weight.detach(), c.head[0].bias.detach()
    W4, b4 = c.head[3].weight.detach(), c.head[3].bias.detach()
    return dict(W1=W1, b1=b1, W2=W2, b2=b2, k=float(fl.alpha.detach()), W3=W3, b3=b3, W4=W4, b4=b4)


def lin(c, r, Wt, b):
    return c @ Wt.T + b, r @ Wt.abs().T


@torch.no_grad()
def ibp_lower(P, f, snr10, lo, hi):
    """f: (n,168); snr10: (n,); lo, hi: (K,) log-age cell bounds -> (n, K) lower bound of s^C over each cell."""
    n, K = f.shape[0], lo.shape[0]
    c0 = torch.stack([((lo + hi) / 2).repeat(n), snr10.repeat_interleave(K)], 1)            # (n*K, 2)
    r0 = torch.stack([((hi - lo) / 2).repeat(n), torch.zeros(n * K)], 1)
    c1, r1 = lin(c0, r0, P['W1'], P['b1'])
    l1, u1 = (c1 - r1).clamp(min=0), (c1 + r1).clamp(min=0)
    c2, r2 = lin((l1 + u1) / 2, (u1 - l1) / 2, P['W2'], P['b2'])
    gl, gu = (c2 - r2).chunk(2, 1); bl, bu = (c2 + 0 * r2 - r2).chunk(2, 1)[1], (c2 + r2).chunk(2, 1)[1]
    gl, gu = (c2 - r2)[:, :c2.shape[1] // 2], (c2 + r2)[:, :c2.shape[1] // 2]
    bl, bu = (c2 - r2)[:, c2.shape[1] // 2:], (c2 + r2)[:, c2.shape[1] // 2:]
    F = f.repeat_interleave(K, 0)
    p1, p2 = gl * F, gu * F
    gfl, gfu = torch.minimum(p1, p2), torch.maximum(p1, p2)
    ml, mu = gfl + bl, gfu + bu                                                            # gamma*f + beta
    k = P['k']
    ml, mu = (k * ml, k * mu) if k >= 0 else (k * mu, k * ml)
    fl, fu = F + ml, F + mu
    c3, r3 = lin((fl + fu) / 2, (fu - fl) / 2, P['W3'], P['b3'])
    l3, u3 = (c3 - r3).clamp(min=0), (c3 + r3).clamp(min=0)
    c4, r4 = lin((l3 + u3) / 2, (u3 - l3) / 2, P['W4'], P['b4'])
    return (c4 - r4).view(n, K)


@torch.no_grad()
def point(P, f, snr10, la):
    """exact score at log-age la (n,) for checking: f' = f + k*(g*f+b)."""
    h = torch.relu(torch.stack([la, snr10], 1) @ P['W1'].T + P['b1']) @ P['W2'].T + P['b2']
    g, b = h.chunk(2, 1); fp = f + P['k'] * (g * f + b)
    return (torch.relu(fp @ P['W3'].T + P['b3']) @ P['W4'].T + P['b4']).squeeze(-1)


def cells():
    edges = np.arange(5.0, A_ENV + 1e-9, W)
    if edges[-1] < A_ENV:
        edges = np.append(edges, A_ENV)
    return torch.tensor(np.log(edges[:-1]), dtype=torch.float32), torch.tensor(np.log(edges[1:]), dtype=torch.float32)


def run(name, mode):
    obj = R.Neural(name); Ps = [weights(m) for m, _ in obj.models]
    for m, _ in obj.models:
        m.eval()
    lo, hi = cells()
    z = np.load(f'/home/claude/work/res/security/eqfar/{name}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    thr = {f: np.array([conformal_thr(np.concatenate([z[f'{g}|clean'][z[f'{g}|y'] == 0] for g in files if g != f]), a)
                        for a in ALPHAS]) for f in files}
    K, T, CHK, B0 = {}, {}, [], {}
    for s, dc, _ in D.test_files():
        f = f'{s}_{dc}'
        if ONLY and f not in ONLY.split(','):
            continue
        t0 = time.time(); d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(71000 + 1000 * s + dc)
        att = np.where(d['y'] == 1)[0]; n = len(att)
        h = v.cap.csi[d['prb'][att]]; snr = v.snr[d['prb'][att]].astype(np.float64)
        xr = torch.from_numpy(d['xr'][att]); snr10 = torch.from_numpy(d['ctx'][att][:, 1].astype(np.float32))

        def lb(xp):
            rel = rel_tensor(xr, torch.from_numpy(xp.astype(np.float32)))
            outs = []
            for (m, _), P in zip(obj.models, Ps):
                fe = pre_film(m.csi, rel)
                outs.append(ibp_lower(P, fe, snr10, lo, hi).min(1).values)
            return torch.stack(outs).mean(0).numpy()
        b0 = lb(d['xp'][att]); B0[f] = b0
        T[f] = b0[:, None] > thr[f][None, :]
        # soundness check: random ages inside the envelope never fall below the bound
        rel = rel_tensor(xr, torch.from_numpy(d['xp'][att]))
        la = torch.log(torch.tensor(np.random.default_rng(0).uniform(5, A_ENV, n), dtype=torch.float32))
        ex = torch.stack([point(P, pre_film(m.csi, rel), snr10, la) for (m, _), P in zip(obj.models, Ps)]).mean(0).numpy()
        CHK.append(float((ex - b0).min()))
        if mode == 'joint':
            k = np.zeros((n, len(DGRID), len(ALPHAS)), np.int32)
            for i, Dv in enumerate(DGRID):
                reps = 1 if Dv == 0 else NR
                for _ in range(reps):
                    sc = b0 if Dv == 0 else lb(noisy_amp(h, snr, np.full(n, Dv), rng))
                    k[:, i] += (sc[:, None] > thr[f][None, :])
                if Dv == 0:
                    k[:, i] *= NR
            K[f] = k
        print(name, mode, f, f'{time.time() - t0:.0f}s', 'min(exact-bound)=%.4f' % CHK[-1], flush=True)
    files = sorted(T)
    if SAVE:
        np.savez_compressed(f'{OUT}/timing_bounds_v26.npz', **B0)
    out = {'alphas': ALPHAS, 'A_env': A_ENV, 'cell_ms': W, 'soundness_min_gap': float(min(CHK)),
           'timing_cont': np.concatenate([T[f] for f in files]).mean(0).tolist()}
    rng = np.random.default_rng(0); boots = []
    for _ in range(2000):
        fs = rng.choice(files, len(files)); boots.append(np.concatenate([T[f] for f in fs]).mean(0))
    out['timing_cont_boot95'] = np.quantile(np.array(boots), 0.05, axis=0).tolist()
    if mode == 'joint':
        allk = np.concatenate([K[f] for f in files])
        out['R'] = NR; out['mc_estimate'] = (allk.min(1) / NR).mean(0).tolist()
        lcb = {f: cp_lower(K[f], NR, ETA1 / len(DGRID)).min(1) for f in files}
        out['sample_certificate'] = (np.concatenate([lcb[f] for f in files]).mean(0) - DELTA).tolist()
        boots = []
        for _ in range(2000):
            fs = rng.choice(files, len(files)); boots.append(np.concatenate([lcb[f] for f in fs]).mean(0))
        out['population_bound_90'] = (np.quantile(np.array(boots), 0.05, axis=0) - DELTA).tolist()
    print(name, mode, {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in out.items()}, flush=True)
    return out


if __name__ == '__main__':
    mode = sys.argv[2] if len(sys.argv) > 2 else 'timing'
    fn = f'{OUT}/cert_ibp_v9.json' if not ONLY else f'{OUT}/cert_ibp_v9_test.json'
    allr = json.load(open(fn)) if os.path.isfile(fn) else {}
    for n in sys.argv[1].split(','):
        allr[f'{n}|{mode}|A{A_ENV:g}|W{W:g}'] = run(n, mode); json.dump(allr, open(fn, 'w'), indent=1)
