"""v10 (anchor-first maintenance) long impostor-free sessions under the mixed-traffic model (stream_v9), physically modelled replication.
Validation: 4 environments x 1 session x 10 min, receiver A, seeds 400_000+ (k_b selection, same rule as the real data).
Test: 4 environments x 3 sessions x 30 min per receiver A and B, NEW seeds 600_000+ (never used before).
Detector: frozen synthetic-trained DeltaFiLM-C (seed 0). Modes: chain q in {0.75, 0.5, 0.25}, anchored q = 0.5.
Reports per-frame FAR on unprotected frames, fallback, block-flag rates, false alerts (gated rule with the validation k_b,
and the ungated rule with the same k_b) per station-hour with exact Poisson intervals.
Output res/syn/longrun_v9.json"""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from dfv2 import synth as Syn, features as F, stream as S
from scipy.stats import binom, chi2
import syn_v7 as Y
import stream_v10 as V
V.LMAX = 8
CONF = [('anchorfirst', 0.75), ('anchorfirst', 0.5), ('anchorfirst', 0.25)]
DUR_T = float(os.environ.get('DUR', '1800'))


def garwood(k, T):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return lo / T, chi2.ppf(0.975, 2 * k + 2) / 2 / T


PARTS = '/home/claude/work/res/syn/longrun_v10_parts'
os.makedirs(PARTS, exist_ok=True)


def sessions(sc, rx, seeds, dur):
    """Per-session replay results are cached in PARTS (resumable; identical seeds give identical sessions)."""
    import gc
    out = {c: [] for c in CONF}
    for env, sd in seeds:
        t0 = time.time(); f = f'{PARTS}/{rx}_{env}_{sd}_{int(dur)}.npz'
        if os.path.isfile(f):
            z = np.load(f)
            for (mode, q) in CONF:
                pre = f'{mode}|{q}|'
                x = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
                x['dur_s'] = float(x['dur_s'][0]); out[(mode, q)].append(x)
            print(rx, env, sd, 'cached', flush=True); continue
        cap = Syn.make_capture(f'v9_{env}_{sd}', env, 0.12, dur, sd, rx, mallory=False)
        v = F.PacketView(cap); L = V.LagScores(v, sc); store = {}
        for (mode, q) in CONF:
            prot = V.protect_mask(v, q, sd + 13)
            x = V.replay(v.t_ms, v.cap.is_mal, prot, L.get, mode)
            out[(mode, q)].append(x)
            for k, val in x.items():
                store[f'{mode}|{q}|{k}'] = np.array([val]) if k == 'dur_s' else val
        np.savez_compressed(f, **store)
        del cap, v, L; gc.collect()
        print(rx, env, sd, f'{time.time() - t0:.0f}s', flush=True)
    return out


def kb_rule(X, q, alpha=0.01):
    q_val = float(np.mean([V.alert(x, 10)[1] for x in X])); q_nom = 1 - (1 - alpha) ** (10 * (1 - q)); p = max(q_val, q_nom)
    for k in range(1, 11):
        if binom.sf(k - 1, 10, p) <= 1e-4 and all(V.onsets(V.alert(x, k)[0]) == 0 for x in X):
            return k, q_val
    return 10, q_val


if __name__ == '__main__':
    m, c = Y.load('dfm6c')[0]; sc = S.StreamScorer(m, c)
    val = sessions(sc, 'A', [(e, 400_000 + 100 * e) for e in (1, 2, 3, 4)], 600.0)
    KB = {cfg: kb_rule(val[cfg], cfg[1]) for cfg in CONF}
    print('k_b', KB, flush=True)
    res = {'kb': {f'{m_}|{q}': KB[(m_, q)] for (m_, q) in CONF}}
    for rx in ('A', 'B'):
        te = sessions(sc, rx, [(e, 600_000 + 100 * e + s) for e in (1, 2, 3, 4) for s in range(3)], DUR_T)
        res[rx] = {}
        for cfg in CONF:
            X = te[cfg]; kb = KB[cfg][0]; H = sum(x['dur_s'] for x in X) / 3600
            K = sum(V.onsets(V.alert(x, kb)[0]) for x in X); Kp = sum(V.onsets(V.alert(x, kb, gated=False)[0]) for x in X)
            far = [x['rej'][x['dec']].mean() for x in X]; fb = [x['fb'][~x['prot']].mean() for x in X]
            r = dict(kb=kb, stations=len(X), station_hours=H, frame_far=float(np.mean(far)), frame_far_max=float(np.max(far)),
                     fallback=float(np.mean(fb)), flag_gated=float(np.mean([V.alert(x, 10)[1] for x in X])),
                     flag_plain=float(np.mean([V.alert(x, 10, gated=False)[1] for x in X])),
                     false_alerts=int(K), per_hour=K / H, ci95=garwood(K, H), false_alerts_plain=int(Kp), per_hour_plain=Kp / H,
                     ci95_plain=garwood(Kp, H))
            res[rx][f'{cfg[0]}|{cfg[1]}'] = r
            print(rx, cfg, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open('/home/claude/work/res/syn/longrun_v10.json', 'w'), indent=1, default=float)
