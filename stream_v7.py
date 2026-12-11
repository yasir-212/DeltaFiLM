"""v7 operational evaluation (see dfv2/stream.py). Evaluation of frozen seed-0 models; the only free parameters are
fixed a priori: alpha = 1% per-frame target, window W = 100 frames, k = smallest value whose binomial tail
P(Bin(W, alpha) >= k) <= 1e-4 AND that produces no false-alert onset on the VALIDATION impostor-free streams.
Usage: python stream_v7.py val m1,m2 | test m1,m2"""
import sys, os, json, time
import numpy as np
from scipy.stats import binom
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(int(os.environ.get("NTH", "2")))
from dfv2 import data as D, features as F, closedloop as CL, models as M, pairs as P, stream as S
CFG = json.load(open('/home/claude/work/final_config.json'))['methods']
OUT = '/home/claude/work/res/security/stream_v7'
os.makedirs(OUT, exist_ok=True)
ALPHA, W = 0.01, 100
BLIND = {'dfm3_csi', 'cnn', 'pearson'}
LOCK = {'dfm6c': 3, 'dfm5': 8, 'mlp6c': 8}


def k_binom():
    for k in range(1, W):
        if binom.sf(k - 1, W, ALPHA) <= 1e-4:
            return k


def load(name, seed=0):
    sp = CFG[name]; kw = dict(sp.get('kw', {}))
    if sp['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and sp.get('ctx') is not None:
        kw['cdim'] = len(sp['ctx'])
    m = M.build(sp['arch'], **kw); m.load_state_dict(torch.load(f'/home/claude/work/res/ckpt/HY/{name}_s{seed}.pt')); m.eval()
    return S.StreamScorer(m, sp.get('ctx'))


def lock_of(name):
    if name in LOCK:
        return LOCK[name]
    return int(json.load(open(f'/home/claude/work/res/policy_selected_lock_{name}.json'))['L'])


def streams(kind):
    if kind == 'val':
        out = []
        for s, cap in D.train_captures((2, 3, 4)):
            v = F.PacketView(cap)
            out.append((f'val_S{s}', CL.subset_view(v, P.time_block_mask(cap, 0.75, 1.0))))
        return out
    return [(f'{s}_{d}', F.PacketView(D.test_capture(s, d))) for s, d, _ in D.test_files()]


CAL = os.environ.get('CAL', 'quantile')       # 'quantile' (pairwise), 'cl' (self-consistent replay), 'online'
RECAL_N, RECAL_EVERY = 500, 100                 # online recalibration: last 500 verified frames, every 100 (fixed a priori)


def evaluate(kind, name):
    fout = f'{OUT}/{kind}_{name}.npz' if CAL == 'quantile' else f'{OUT}/{kind}_{name}_{CAL}cal.npz'
    if os.path.isfile(fout):
        return
    sc = load(name); L = lock_of(name)
    store, meta = {}, {}
    for tag, v in streams(kind):
        t0 = time.time()
        cut = S.split_index(v)
        tau = S.calibrate(v, sc, ALPHA, cut)[0] if CAL == 'quantile' else S.calibrate_cl(v, sc, ALPHA, cut, L)[0]
        rng = np.random.default_rng(11)
        v0 = S.bob_only(v)
        rc = rc0 = None
        if CAL == 'online':
            rc = dict(N=RECAL_N, every=RECAL_EVERY, alpha=ALPHA, lag=S.bob_lag_scores(v, sc, L))
            rc0 = dict(N=RECAL_N, every=RECAL_EVERY, alpha=ALPHA, lag=S.bob_lag_scores(v0, sc, L))
        h1 = S.run(v, sc, tau, L_lock=L, start=cut, recal=rc)
        h0 = S.run(v0, sc, tau, L_lock=L, start=S.split_index(v0), recal=rc0)
        runs = {'h1': h1, 'h0': h0}
        if kind == 'test' and name not in BLIND:
            runs['h1att'] = S.run(v, sc, tau, L_lock=L, start=cut, attack=True, rng=rng, recal=rc)
        for r, res in runs.items():
            for k in ('t', 'mal', 'rej', 'cap', 'score', 'tau'):
                store[f'{tag}|{r}|{k}'] = res[k]
            meta[f'{tag}|{r}'] = dict(n_capture=res['n_capture'], n_reanchor=res['n_reanchor'], dur_s=res['dur_s'])
        meta[f'{tag}|tau'] = tau
        print(kind, name, tag, f'tau={tau:.3f}', f'{time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(fout, **store)
    json.dump(meta, open(fout.replace('.npz', '.json'), 'w'))


if __name__ == '__main__':
    print('k_binom', k_binom())
    for n in sys.argv[2].split(','):
        evaluate(sys.argv[1], n)
