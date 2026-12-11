"""v10: forced-abstention defence (stale-anchor re-anchoring), rule fixed before evaluation.
Rule: the AP keeps the mean gap g of the station's last (up to) 300 protected-frame gaps (causal; active after 20 gaps).
When an unprotected frame claims the station and the station's last protected frame is older than T_s = KAPPA * g
(KAPPA = 10: for geometric gaps a gap exceeds ten means with probability ~e^-10), the AP solicits a protected frame
(SA Query). A genuine station answers with a protected frame, which re-anchors PLA; a jammed station cannot, and the AP
raises an alert after the SA Query timeout. One solicitation per stale period.
Evaluated: (a) solicitations per station-hour on impostor-free streams (real validation and test streams, all q, frame
loss, long simulated sessions); (b) forced abstention by jamming: the station's frames are removed for D = 3 s starting at
five equally spaced times in each attacked test stream; reported: time from jamming onset to the solicitation and number
of impostor frames handled without PLA before it. Output res/security/stale_anchor_v10.json"""
import sys, json, glob
import numpy as np
sys.path.insert(0, '/home/claude/work')
import report_v10 as R
KAPPA, NG, MING, D_JAM = 10.0, 300, 20, 3000.0


def solicitations(t, prot, mal):
    """count of solicitations on a frame sequence (t ms, protected flags, impostor flags); returns count, hours."""
    gaps = []; last = None; n = 0; stale_open = False
    for j in range(len(t)):
        if prot[j]:
            if last is not None:
                gaps.append(t[j] - last); gaps = gaps[-NG:]
            last = t[j]; stale_open = False; continue
        if last is None or len(gaps) < MING:
            continue
        if not stale_open and t[j] - last > KAPPA * np.mean(gaps):
            n += 1; stale_open = True
    return n, (t[-1] - t[0]) / 3.6e6


def jam(t, prot, mal, t0):
    """remove the station's frames in [t0, t0 + D_JAM); return (ms from t0 to solicitation, impostor frames before it)."""
    keep = mal | (t < t0) | (t >= t0 + D_JAM)
    t, prot, mal = t[keep], prot[keep], mal[keep]
    gaps = []; last = None
    for j in range(len(t)):
        if prot[j]:
            if last is not None:
                gaps.append(t[j] - last); gaps = gaps[-NG:]
            last = t[j]; continue
        if t[j] < t0 or last is None or len(gaps) < MING:
            continue
        if t[j] >= t0 + D_JAM:
            return None
        if t[j] - last > KAPPA * np.mean(gaps):
            before = int(((t >= t0) & (t < t[j]) & mal).sum())
            return float(t[j] - t0), before, float(KAPPA * np.mean(gaps))
    return None


def rate_table(runs, keyset):
    out = {}
    for (mode, q, r), X in runs.items():
        if r != 'h0' or (mode, q) not in keyset:
            continue
        N = H = 0.0
        for x in X.values():
            n, h = solicitations(x['t'], x['prot'].astype(bool), x['mal'].astype(bool)); N += n; H += h
        out[f'{mode}|{q}'] = dict(solicitations=int(N), hours=H, per_hour=N / H)
    return out


if __name__ == '__main__':
    res = {'kappa': KAPPA, 'jam_ms': D_JAM}
    cfg = {('chain', 0.75), ('chain', 0.5), ('chain', 0.25), ('anchored', 0.5), ('anchored', 1.0), ('chain', 1.0)}
    for kind in ('val', 'test'):
        res[f'{kind}_rate'] = rate_table(R.load(kind, 'dfm6c', 'none', 'v9'), cfg)
        print(kind, res[f'{kind}_rate'], flush=True)
    for L in ('l10', 'l30', 'burst'):
        res[f'test_rate_{L}'] = rate_table(R.load('test', 'dfm6c', L, 'v9'), {('chain', 0.5)}); print(L, res[f'test_rate_{L}'], flush=True)
    for ver, d in (('v9', 'longrun_v9_parts'), ('v10', 'longrun_v10_parts')):
        acc = {}
        for f in sorted(glob.glob(f'/home/claude/work/res/syn/{d}/*_1800.npz')):
            z = np.load(f); rx = f.split('/')[-1][0]
            for pre in sorted({k.rsplit('|', 1)[0] for k in z.files}):
                n, h = solicitations(z[pre + '|t'], z[pre + '|prot'].astype(bool), z[pre + '|mal'].astype(bool))
                a = acc.setdefault(f'{rx}|{pre}', [0, 0.0]); a[0] += n; a[1] += h
        res[f'longrun_{ver}'] = {k: dict(solicitations=v[0], hours=v[1], per_hour=v[0] / v[1]) for k, v in acc.items()}
        print(ver, res[f'longrun_{ver}'], flush=True)
    runs = R.load('test', 'dfm6c', 'none', 'v9')
    for (mode, q) in (('chain', 0.5), ('chain', 0.75), ('chain', 0.25), ('anchored', 1.0)):
        X = runs[(mode, q, 'h1att')]; out = []
        for x in X.values():
            t, prot, mal = x['t'], x['prot'].astype(bool), x['mal'].astype(bool)
            for t0 in np.linspace(t[0] + 2000, t[-1] - D_JAM - 500, 5):
                r = jam(t, prot, mal, t0)
                if r is not None:
                    out.append(r)
        a = np.array(out)
        res[f'jam|{mode}|{q}'] = dict(trials=len(a), delay_med_ms=float(np.median(a[:, 0])), delay_max_ms=float(a[:, 0].max()),
                                      imp_before_med=float(np.median(a[:, 1])), imp_before_max=int(a[:, 1].max()),
                                      Ts_med_ms=float(np.median(a[:, 2])), delays_ms=a[:, 0].tolist(), imp_before=a[:, 1].astype(int).tolist())
        print('jam', mode, q, {k: v for k, v in res[f'jam|{mode}|{q}'].items() if not isinstance(v, list)}, flush=True)
    json.dump(res, open('/home/claude/work/res/security/stale_anchor_v10.json', 'w'), indent=1, default=float)
