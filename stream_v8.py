"""v8 operational evaluation (closed-loop replay of real frame streams), confirmatory protocol fixed before any v8 test
replay:
  * causal warm-up: the first N0 = 500 verified frames of the session (about 5.5 s) -- no knowledge of session length;
  * modes: 'fresh'  = fresh-mode maintenance with lock-out and cryptographic re-anchoring (v7 design), self-consistent
                      warm-up calibration and online recalibration (last 500 verified frames, every 100);
           'verq'   = verified-anchored maintenance with a fraction q in {1, 0.5, 0.25} of protected frames
                      (dfv2/stream.run_verified); no reference capture is possible by construction;
  * alpha = 1% per-frame target; block alert (10 blocks of 10 frames) with k_b fixed on the VALIDATION streams of the same
    mode and detector by the v7 rule (stream_report_v8).
Power-invariant detectors (no attacker-controlled input) are not re-run under attack: their attacked replay is identical.
Usage: python stream_v8.py val|test fresh|ver1|ver0.5|ver0.25 m1,m2,..."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(int(os.environ.get('NTH', '2')))
from dfv2 import stream as S
import stream_v7 as V7
OUT = '/home/claude/work/res/security/stream_v8'
os.makedirs(OUT, exist_ok=True)
ALPHA, N0 = 0.01, 500
INVARIANT = {'dfm3_csi', 'cnn', 'pearson', 'dfm2i'}


def warm_end(v):
    bob = np.where(~v.cap.is_mal)[0]
    return int(bob[N0 - 1]) if len(bob) > 4 * N0 else int(bob[len(bob) // 5])


def evaluate(kind, mode, name):
    fout = f'{OUT}/{kind}_{mode}_{name}.npz'
    if os.path.isfile(fout):
        return
    sc = V7.load(name); store, meta = {}, {}
    L = V7.lock_of(name) if mode == 'fresh' else None
    for tag, v in V7.streams(kind):
        t0 = time.time(); rng = np.random.default_rng(11)
        v0 = S.bob_only(v); cut, cut0 = warm_end(v), warm_end(v0)
        if mode == 'fresh':
            tau = S.calibrate_cl(v, sc, ALPHA, cut, L)[0]
            rc = dict(N=500, every=100, alpha=ALPHA, lag=S.bob_lag_scores(v, sc, L))
            rc0 = dict(N=500, every=100, alpha=ALPHA, lag=S.bob_lag_scores(v0, sc, L))
            runs = {'h1': S.run(v, sc, tau, L_lock=L, start=cut, recal=rc),
                    'h0': S.run(v0, sc, S.calibrate_cl(v0, sc, ALPHA, cut0, L)[0], L_lock=L, start=cut0, recal=rc0)}
            if kind == 'test' and name not in INVARIANT:
                runs['h1att'] = S.run(v, sc, tau, L_lock=L, start=cut, attack=True, rng=rng, recal=rc)
        else:
            q = float(mode[3:])
            runs = {'h1': S.run_verified(v, sc, q, cut, ALPHA), 'h0': S.run_verified(v0, sc, q, cut0, ALPHA)}
            if kind == 'test' and name not in INVARIANT:
                runs['h1att'] = S.run_verified(v, sc, q, cut, ALPHA, attack=True, rng=rng)
        for r, res in runs.items():
            for k in ('t', 'mal', 'rej', 'cap', 'score', 'tau', 'age'):
                store[f'{tag}|{r}|{k}'] = res[k]
            meta[f'{tag}|{r}'] = dict(n_capture=res['n_capture'], n_reanchor=res['n_reanchor'], dur_s=res['dur_s'])
        print(kind, mode, name, tag, f'{time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(fout, **store)
    json.dump(meta, open(fout.replace('.npz', '.json'), 'w'))


if __name__ == '__main__':
    for n in sys.argv[3].split(','):
        evaluate(sys.argv[1], sys.argv[2], n)
