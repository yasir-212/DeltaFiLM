"""v7 operational report from res/security/stream_v7 (online-recalibrated runs by default; SUF='' for session-start
calibration only). Alert rules, parameters fixed on VALIDATION streams only:
  kofw : >= k of the last W=100 frames rejected; k = smallest k >= k_binom (binomial tail <= 1e-4 at alpha) with no
         false-alert onset on any validation H0 stream (pre-registered in stream_v7.py).
  block: the last 100 frames in B=10 blocks of b=10; alert while >= k_b blocks contain a rejection; k_b = smallest k
         with binomial tail P(Bin(B, q) >= k) <= 1e-4 for the validation block-flag rate q, and no validation onset.
Usage: SUF=_onlinecal python stream_report_v7.py m1,m2,..."""
import sys, os, json
import numpy as np
from scipy.stats import binom
sys.path.insert(0, '/home/claude/work')
from dfv2 import stream as S
from stream_v7 import k_binom, W, OUT
SUF = os.environ.get('SUF', '_onlinecal')
b_, B_ = 10, 10


def load(kind, name):
    z = np.load(f'{OUT}/{kind}_{name}{SUF}.npz'); meta = json.load(open(f'{OUT}/{kind}_{name}{SUF}.json'))
    tags = sorted({k.split('|')[0] for k in z.files}); runs = {}
    for t in tags:
        for r in ('h0', 'h1', 'h1att'):
            if f'{t}|{r}|rej' in z.files:
                runs[(t, r)] = {k: z[f'{t}|{r}|{k}'] for k in ('t', 'mal', 'rej', 'cap', 'score')} | meta[f'{t}|{r}']
    return tags, runs, meta


def rule(kind, k):
    if kind == 'kofw':
        return lambda rej: S.alerts(rej, W, k)
    return lambda rej: S.block_alerts(rej, b_, B_, k)


def choose(name):
    tags, runs, _ = load('val', name)
    h0 = [runs[(t, 'h0')] for t in tags]
    ok = lambda f: all(S.alert_stats_from(f(x['rej']), x['t'])['onsets'] == 0 for x in h0)
    k_w = next((k for k in range(k_binom(), W + 1) if ok(rule('kofw', k))), W)
    q = float(np.concatenate([x['rej'][:len(x['rej']) // b_ * b_].reshape(-1, b_).any(1) for x in h0]).mean())
    k_b = next((k for k in range(1, B_ + 1) if binom.sf(k - 1, B_, q) <= 1e-4 and ok(rule('block', k))), B_)
    return dict(kofw=k_w, block=k_b, q_block_val=q, val_frame_far=float(np.mean([x['rej'].mean() for x in h0])))


def test_metrics(name, ks):
    tags, runs, meta = load('test', name)
    out = {}
    for r in ('h0', 'h1', 'h1att'):
        if (tags[0], r) not in runs:
            continue
        X = [runs[(t, r)] for t in tags]
        o = dict(frame_far=float(np.mean([x['rej'][~x['mal']].mean() for x in X])),
                 frame_far_max=float(np.max([x['rej'][~x['mal']].mean() for x in X])),
                 hours=float(sum(x['dur_s'] for x in X) / 3600.0))
        if r != 'h0':
            o.update(frame_pd=float(np.mean([x['rej'][x['mal']].mean() for x in X])), captures=int(sum(x['n_capture'] for x in X)),
                     captured_frac=float(np.mean([x['cap'].mean() for x in X])),
                     reanchor_per_s=float(sum(x['n_reanchor'] for x in X) / sum(x['dur_s'] for x in X)))
        for kind in ('kofw', 'block'):
            f = rule(kind, ks[kind]); als = [f(x['rej']) for x in X]
            if r == 'h0':
                on = sum(S.alert_stats_from(a, x['t'])['onsets'] for a, x in zip(als, X))
                o[kind] = dict(false_alert_onsets=on, false_alerts_per_hour=on / o['hours'],
                               alert_time_frac=float(np.mean([a.mean() for a in als])))
            else:
                dl = [float(x['t'][np.argmax(a)] - x['t'][np.argmax(x['mal'])]) for a, x in zip(als, X) if a.any()]
                o[kind] = dict(streams_alerted=len(dl), n_streams=len(X), delay_ms_median=float(np.median(dl)) if dl else np.nan,
                               delay_ms_max=float(np.max(dl)) if dl else np.nan,
                               imp_frames_under_alert=float(np.mean([a[x['mal']].mean() for a, x in zip(als, X)])))
        out[r] = o
    return out


if __name__ == '__main__':
    res = {}
    for n in sys.argv[1].split(','):
        ks = choose(n)
        res[n] = dict(ks=ks, **test_metrics(n, ks))
        print(n, json.dumps(res[n]))
    json.dump(dict(W=W, b=b_, B=B_, k_binom=k_binom(), suffix=SUF, res=res), open(f'{OUT}/report{SUF}.json', 'w'), indent=1)
