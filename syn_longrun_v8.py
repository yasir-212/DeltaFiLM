"""v8: long impostor-free sessions for false alerts per station-hour (synthetic receivers A and B).
12 stations per receiver (4 environments x 3 independent sessions of 10 min; geometry seeds never used before), each
replayed with the frozen synthetic-trained DeltaFiLM-C (seed 0) in the two maintenance modes of the paper:
  anchored (q = 1): reference = previous verified frame;  fresh: lock-out L = 3, A_max = 100 ms.
Causal warm-up of 500 verified frames, online recalibration (last 500 verified frames, every 100), alpha = 1%, and the
block alert with k_b = 7 (the value fixed on the real validation streams). Fast exact replay: without an impostor the
reference lag is at most L frames, so all needed scores are precomputed (dfv2/stream.bob_lag_scores logic).
Output res/syn/longrun_v8.json"""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '2')))
from dfv2 import synth as Syn, features as F, stream as S, models as M
from scipy.stats import chi2
import syn_v7 as Y
ALPHA, KB, L, N0 = 0.01, 7, 3, 500
DUR = float(os.environ.get('DUR', '600'))


def scorer():
    m, c = Y.load('dfm6c')[0]
    return S.StreamScorer(m, c)


def replay(Sm, t, mode):
    n = len(t)
    # warm-up calibration on the first N0 frames
    if mode == 'anchored':
        lag1 = Sm[:, 1]
        tau = S.conformal(lag1[1:N0], ALPHA); rej = np.zeros(n, bool)
        hist = list(lag1[1:N0])
        for k in range(N0, n):
            rej[k] = lag1[k] > tau
            hist.append(lag1[k]); hist = hist[-500:]
            if (k - N0 + 1) % 100 == 0:
                tau = S.conformal(np.array(hist), ALPHA)
        return rej[N0:]
    tau = S.solve_tau(Sm[:N0], t[:N0], ALPHA, L)[0]
    ref, run, rej = N0 - 1, 0, np.zeros(n, bool)
    for k in range(N0, n):
        if (k - N0) % 100 == 0 and k > N0:
            tau = S.solve_tau(Sm[k - 500:k], t[k - 500:k], ALPHA, L)[0]
        lag = k - ref
        s = Sm[k, lag]
        if s <= tau:
            ref, run = k, 0
        else:
            rej[k] = True; run += 1
            if run >= L or t[k] - t[ref] > 100.0:
                ref, run = k, 0
    return rej[N0:]


def garwood(k, T):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return lo / T, hi / T


if __name__ == '__main__':
    sc = scorer(); res = {}
    for rx in ('A', 'B'):
        per = {'anchored': [], 'fresh': []}
        for env in (1, 2, 3, 4):
            for sess in range(3):
                t0 = time.time()
                cap = Syn.make_capture(f'long_{env}_{sess}', env, 0.12, DUR, 300_000 + 100 * env + sess, rx, mallory=False)
                v = F.PacketView(cap)
                bob, tt, Sm = S.bob_lag_scores(v, sc, L)
                for mode in per:
                    rej = replay(Sm, tt, mode)
                    al = S.block_alerts(rej, 10, 10, KB)
                    on = S.alert_stats_from(al, tt[N0:])['onsets']
                    per[mode].append(dict(env=env, sess=sess, frames=int(len(rej)), hours=float((tt[-1] - tt[N0]) / 3.6e6),
                                          far=float(rej.mean()), onsets=int(on), alert_frac=float(al.mean()),
                                          block_rate=float(rej[:len(rej) // 10 * 10].reshape(-1, 10).any(1).mean())))
                print(rx, env, sess, {m: (round(per[m][-1]['far'], 4), per[m][-1]['onsets']) for m in per}, f'{time.time() - t0:.0f}s', flush=True)
        res[rx] = {}
        for mode, rows in per.items():
            H = sum(r['hours'] for r in rows); K = sum(r['onsets'] for r in rows)
            res[rx][mode] = dict(stations=len(rows), station_hours=H, frame_far=float(np.mean([r['far'] for r in rows])),
                                 frame_far_max=float(np.max([r['far'] for r in rows])), false_alerts=K, per_hour=K / H,
                                 ci95=garwood(K, H), sessions_with_alert=int(sum(r['onsets'] > 0 for r in rows)),
                                 block_rate=float(np.mean([r['block_rate'] for r in rows])), rows=rows)
            print(rx, mode, {k: v for k, v in res[rx][mode].items() if k != 'rows'}, flush=True)
    json.dump(res, open('/home/claude/work/res/syn/longrun_v8.json', 'w'), indent=1)
