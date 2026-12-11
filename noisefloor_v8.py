"""v8: joint timing + over-the-air power certificate (Corollary cor:ext) with rigorous finite-sample control.

Feasible set: transmit-power offsets D in {0, -1, ..., -15} dB (discrete 1-dB power steps) and reference ages a in the
envelope [5, A] ms on a 1-ms grid (plus the coarser points 17.5, 20, 25, 30, 40, 50 ms), for A in ENVS.
For every impostor pair, offset D and receiver-noise draw r (R = 128 draws per D < 0; D = 0 adds no noise), we compute
the five-seed ensemble CSI term s^C(x^(D,r), a, SNR_ref) for every age a, take the running minimum over ages, and count
hits k[i, D, A] = #{r : min_{a <= A} s^C > tau}. 'fixed' = the pair's own (measured) age only (power alone).
Thresholds: leave-one-capture-out conformal (eqfar_loco_v8).
  * mc_estimate        : mean_i min_D k/R  (a Monte-Carlo estimate, NOT a bound by itself)
  * sample_certificate : LCB_i = min_D ClopperPearson_lower(k_iD, R; eta1/|D|), eta1 = 1e-3; on the event that at most a
                         fraction delta = 0.02 of the pairs violate their LCB (prob >= 1 - eta1/delta = 0.95, Markov),
                         mean_i min_D p_iD >= mean_i LCB_i - delta for this impostor sample.
  * population_bound_90: one-sided 95% capture-level cluster bootstrap of mean_i LCB_i, minus delta (overall level 90%).
Output res/security/sigattack/noisefloor_v8.json"""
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
DGRID = np.arange(0, -16, -1.0)
NR, ETA1, DELTA = int(os.environ.get('NR', '128')), 1e-3, 0.02
AGRID = np.concatenate([np.arange(5, 16, 1.0), [17.5, 20, 25, 30, 40, 50]])
ENVS = [15, 20, 25, 30, 40, 50]
TAGS = ['fixed'] + [str(e) for e in ENVS]
ONLY = os.environ.get('ONLY')  # optional comma list of capture ids (timing test)


def cp_lower(k, n, a):
    return np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.0)


def pre_film(csi, rel):
    er, ep = csi.embed(rel[:, 0:1]), csi.embed(rel[:, 1:2])
    parts = [torch.abs(er - ep)]
    if csi.emb_mode == 'diffprod':
        parts.append(er * ep)
    if csi.rel is not None:
        parts.append(csi.rel(rel[:, 2:4]).mean(-1))
    if csi.dense is not None:
        parts.append(csi.dense(rel[:, :3].flatten(1)))
    return csi.fbn(torch.cat(parts, 1))


@torch.no_grad()
def scores_all_ages(models, xr, xp, n_own):
    """returns (len(TAGS), n): s^C at the measured age ('fixed') and min over ages <= A for every envelope A."""
    rel = rel_tensor(torch.from_numpy(xr), torch.from_numpy(xp))
    n_own = torch.from_numpy(n_own)
    f0 = [m.csi and pre_film(m.csi, rel) for m, _ in models]
    def s_at(nv):
        return np.mean([m.csi.head(m.csi.film(f, nv)).squeeze(-1).numpy() for (m, _), f in zip(models, f0)], 0)
    out = np.empty((len(TAGS), len(xr)), np.float32)
    own = s_at(n_own); out[0] = own
    run = own.copy(); j = 0
    for e_i, A in enumerate(ENVS):
        while j < len(AGRID) and AGRID[j] <= A:
            nv = n_own.clone(); nv[:, 0] = float(np.log(AGRID[j]))
            run = np.minimum(run, s_at(nv)); j += 1
        out[1 + e_i] = run
    return out


def run(name):
    obj = R.Neural(name)
    for m, _ in obj.models:
        m.eval()
        assert getattr(m.csi, 'ctx_mode', None) == 'film'
    z = np.load(f'/home/claude/work/res/security/eqfar/{name}.npz'); files = sorted({k.split('|')[0] for k in z.files})
    thr = {f: np.array([conformal_thr(np.concatenate([z[f'{g}|clean'][z[f'{g}|y'] == 0] for g in files if g != f]), a)
                        for a in ALPHAS]) for f in files}
    K = {}
    for s, dc, _ in D.test_files():
        f = f'{s}_{dc}'
        if ONLY and f not in ONLY.split(','):
            continue
        t0 = time.time()
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(71000 + 1000 * s + dc)
        att = np.where(d['y'] == 1)[0]
        h = v.cap.csi[d['prb'][att]]; snr = v.snr[d['prb'][att]].astype(np.float64); n = len(att)
        xr = d['xr'][att]; n_own = d['ctx'][att][:, 0:2].astype(np.float32)
        k = np.zeros((n, len(DGRID), len(TAGS), len(ALPHAS)), np.int32)
        for i, Dv in enumerate(DGRID):
            reps = 1 if Dv == 0 else NR
            for _ in range(reps):
                xp = noisy_amp(h, snr, np.full(n, Dv), rng).astype(np.float32) if Dv < 0 else d['xp'][att]
                sc = scores_all_ages(obj.models, xr, xp, n_own)          # (TAGS, n)
                k[:, i] += (sc.T[:, :, None] > thr[f][None, None, :])
            if Dv == 0:
                k[:, i] *= NR                                            # deterministic: no added noise
        K[f] = k
        print(name, f, f'{time.time() - t0:.0f}s', flush=True)
    files = sorted(K)
    out = {'alphas': ALPHAS, 'R': NR, 'eta1': ETA1, 'delta': DELTA, 'grid_dB': DGRID.tolist(),
           'age_grid_ms': AGRID.tolist(), 'tags': TAGS}
    allk = np.concatenate([K[f] for f in files])                         # (N, D, T, A)
    out['mc_estimate'] = (allk.min(1) / NR).mean(0).tolist()            # (T, A)
    out['timing_only'] = (allk[:, 0] / NR).mean(0).tolist()             # D = 0: deterministic timing floor
    out['fixed_offset_mc'] = (allk / NR).mean(0).min(0).tolist()
    lcb = {f: cp_lower(K[f], NR, ETA1 / len(DGRID)).min(1) for f in files}  # (n, T, A)
    mean_lcb = np.concatenate([lcb[f] for f in files]).mean(0)
    out['sample_certificate'] = (mean_lcb - DELTA).tolist()
    rng = np.random.default_rng(0); boots = []
    for _ in range(2000):
        fs = rng.choice(files, len(files)); boots.append(np.concatenate([lcb[f] for f in fs]).mean(0))
    out['population_bound_90'] = (np.quantile(np.array(boots), 0.05, axis=0) - DELTA).tolist()
    for key in ('timing_only', 'mc_estimate', 'sample_certificate', 'population_bound_90'):
        print(name, key, {t: np.round(np.array(out[key])[j], 4).tolist() for j, t in enumerate(TAGS)}, flush=True)
    return out


if __name__ == '__main__':
    f = f'{OUT}/noisefloor_v8.json' if not ONLY else f'{OUT}/noisefloor_v8_test.json'
    allr = json.load(open(f)) if os.path.isfile(f) else {}
    for n in sys.argv[1].split(','):
        allr[n] = run(n); json.dump(allr, open(f, 'w'), indent=1)
