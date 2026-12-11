"""v8 operational report (closed-loop replay of the 28 real test streams; rules fixed on validation streams).
Age envelope (anchored modes): A_op = smallest A in {15,20,25,30,40,50,100} ms whose fallback rate (legitimate frames
whose reference is older than A) is <= 5% on the validation streams with q = 1 (the age depends only on traffic, not
on the detector). Beyond the envelope a frame is checked cryptographically: legitimate frames pass (accepted, cost one
challenge), impostor frames fail (rejected). Fresh mode keeps its own A_max = 100 ms rule (no envelope).
Block alert: k_b = smallest k with P(Bin(10, q_val) >= k) <= 1e-4 and no false-alert onset on the validation impostor-free
streams of the same mode and detector. Output res/security/stream_v8/report.json"""
import sys, os, json
import numpy as np
from scipy.stats import binom, chi2
sys.path.insert(0, '/home/claude/work')
from dfv2 import stream as S
OUT = '/home/claude/work/res/security/stream_v8'
GRID_A = [15, 20, 25, 30, 40, 50, 100]


def load(kind, mode, name):
    z = np.load(f'{OUT}/{kind}_{mode}_{name}.npz'); meta = json.load(open(f'{OUT}/{kind}_{mode}_{name}.json'))
    tags = sorted({k.split('|')[0] for k in z.files}); runs = {}
    for t in tags:
        for r in ('h0', 'h1', 'h1att'):
            if f'{t}|{r}|rej' in z.files:
                runs[(t, r)] = {k: z[f'{t}|{r}|{k}'] for k in ('t', 'mal', 'rej', 'cap', 'score', 'tau', 'age')} | meta[f'{t}|{r}']
    return tags, runs


def choose_aop():
    tags, runs = load('val', 'ver1', 'dfm6c')
    ages = np.concatenate([runs[(t, 'h0')]['age'] for t in tags])
    for A in GRID_A:
        if (ages > A).mean() <= 0.05:
            return A, float((ages > A).mean())
    return GRID_A[-1], float((ages > GRID_A[-1]).mean())


def apply_env(x, A):
    """decisions with the age envelope: beyond A -> crypto fallback (legit accepted, impostor rejected)."""
    if A is None:
        return x['rej'].copy(), np.zeros(len(x['rej']), bool)
    fb = x['age'] > A
    rej = x['rej'].copy(); rej[fb] = x['mal'][fb]
    return rej, fb


def choose_kb(mode, name, A):
    tags, runs = load('val', mode, name)
    H0 = [apply_env(runs[(t, 'h0')], A)[0] for t in tags]
    q = float(np.concatenate([r[:len(r) // 10 * 10].reshape(-1, 10).any(1) for r in H0]).mean())
    for k in range(1, 11):
        if binom.sf(k - 1, 10, q) <= 1e-4 and all(S.alert_stats_from(S.block_alerts(r, 10, 10, k), runs[(t, 'h0')]['t'])['onsets'] == 0 for r, t in zip(H0, tags)):
            return k, q
    return 10, q


def garwood(k, T):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return lo / T, chi2.ppf(0.975, 2 * k + 2) / 2 / T


def test(mode, name, A, kb):
    tags, runs = load('test', mode, name)
    out = {}
    for r in ('h0', 'h1', 'h1att'):
        if (tags[0], r) not in runs:
            if r == 'h1att':
                out['h1att'] = dict(out['h1']); out['h1att']['invariant'] = True
            continue
        X = [runs[(t, r)] for t in tags]; D = [apply_env(x, A) for x in X]
        far = [float(rj[~x['mal']].mean()) for x, (rj, fb) in zip(X, D)]
        o = dict(frame_far=float(np.mean(far)), frame_far_max=float(np.max(far)),
                 fallback=float(np.mean([fb[~x['mal']].mean() for x, (rj, fb) in zip(X, D)])),
                 hours=float(sum(x['dur_s'] for x in X) / 3600.0))
        als = [S.block_alerts(rj, 10, 10, kb) for rj, _ in D]
        if r == 'h0':
            on = [S.alert_stats_from(a, x['t'])['onsets'] for a, x in zip(als, X)]
            o.update(false_alerts=int(sum(on)), per_hour=sum(on) / o['hours'], ci=garwood(int(sum(on)), o['hours']),
                     sessions_with_false_alert=int(sum(k > 0 for k in on)), n_sessions=len(X))
        else:
            dl = [float(x['t'][np.argmax(a)] - x['t'][np.argmax(x['mal'])]) for a, x in zip(als, X) if a.any()]
            o.update(frame_pd=float(np.mean([rj[x['mal']].mean() for x, (rj, fb) in zip(X, D)])),
                     captured=float(np.mean([x['cap'].mean() for x in X])), alerted=len(dl), n_streams=len(X),
                     delay_med=float(np.median(dl)) / 1e3 if dl else np.nan, delay_max=float(np.max(dl)) / 1e3 if dl else np.nan,
                     cover=float(np.mean([a[x['mal']].mean() for a, x in zip(als, X)])))
        out[r] = o
    return out


if __name__ == '__main__':
    A, fbv = choose_aop(); print('A_op', A, 'val fallback', round(fbv, 4))
    res = {'A_op': A, 'val_fallback': fbv, 'runs': {}}
    for mode in sys.argv[1].split(','):
        for name in sys.argv[2].split(','):
            if not os.path.isfile(f'{OUT}/test_{mode}_{name}.npz'):
                continue
            Am = None if mode == 'fresh' else A
            kb, q = choose_kb(mode, name, Am)
            r = dict(kb=kb, q_val=q, **test(mode, name, Am, kb)); res['runs'][f'{mode}|{name}'] = r
            h0, h1, ha = r['h0'], r['h1'], r['h1att']
            print(f"{mode:7s} {name:9s} kb {kb} | H0 FAR {100*h0['frame_far']:.2f} (max {100*h0['frame_far_max']:.1f}) fb {100*h0['fallback']:.1f} FA {h0['false_alerts']} ({h0['sessions_with_false_alert']}/{h0['n_sessions']}) | "
                  f"PD {100*h1['frame_pd']:.1f} att {100*ha['frame_pd']:.1f} capt {100*h1['captured']:.2f} | alerted {ha['alerted']} delay {ha['delay_med']:.2f}/{ha['delay_max']:.2f} cover {100*h1['cover']:.1f}/{100*ha['cover']:.1f}", flush=True)
    json.dump(res, open(f'{OUT}/report.json', 'w'), indent=1, default=float)
