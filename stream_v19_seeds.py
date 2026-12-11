"""v19: stream_v9_run.py with the model seed as a parameter (review item B2). Output res/security/stream_v19_seeds/s<seed>/."""
"""v9 closed-loop replay of the real streams under the mixed-traffic model (stream_v9). Protocol fixed before any test
replay: modes {anchored, chain}, q in {1, 0.75, 0.5, 0.25} (Bernoulli per Bob frame, seed 1000*s+d / validation tag),
alpha = 1%, A_op = 20 ms, causal warm-up of 150 protected frames, fade-gated block alert with k_b fixed on validation.
For q = 1 every Bob frame is protected, so PLA decides only impostor frames (no legitimate frame can be falsely rejected).
Contention variants (test, chain, q=0.5): random loss of 10% / 30% of all frames, and bursty loss (Gilbert-Elliott:
mean burst 5 frames, 10% loss).
Usage: python stream_v9_run.py val|test m1,m2,... [loss]"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from dfv2 import stream as S
from dfv2.closedloop import subset_view
import stream_v7 as V7
import stream_v9 as V
SEED = int(os.environ['MSEED'])
OUT = f'/home/claude/work/res/security/stream_v19_seeds/s{SEED}'
os.makedirs(OUT, exist_ok=True)
INVARIANT = {'dfm3_csi', 'cnn', 'pearson', 'dfm2i'}
QS = [1.0, 0.75, 0.5, 0.25]
MODES = ['anchored', 'chain']
KEYS = ('t', 'mal', 'prot', 'dec', 'rej', 'fb', 'fade', 'cap', 'score', 'age')


def loss_mask(n, kind, rng):
    if kind == 'none':
        return np.ones(n, bool)
    if kind in ('l10', 'l30'):
        return rng.random(n) >= (0.10 if kind == 'l10' else 0.30)
    keep = np.ones(n, bool); bad = False                       # Gilbert-Elliott, stationary loss 10%, mean burst 5
    p_gb, p_bg = 0.2 * 0.1 / 0.9, 0.2
    for i in range(n):
        bad = (rng.random() < p_gb) if not bad else (rng.random() >= p_bg)
        keep[i] = not bad
    return keep


def evaluate(kind, name, loss='none'):
    fout = f'{OUT}/{kind}_{name}_{loss}.npz'
    if os.path.isfile(fout):
        return
    sc = V7.load(name, SEED); store = {}
    for tag, v in V7.streams(kind):
        t0 = time.time(); seed = 900 + 7 * int(tag[-1]) if kind == 'val' else 1000 * int(tag.split('_')[0]) + int(tag.split('_')[1])
        if loss != 'none':
            v = subset_view(v, loss_mask(len(v.cap), loss, np.random.default_rng(seed + 77)))
        v0 = S.bob_only(v)
        Lf = V.LagScores(v, sc)
        La = V.LagScores(v, sc, attack=True, rng=np.random.default_rng(11), blind=name in INVARIANT) if kind == 'test' else None
        L0 = V.LagScores(v0, sc)
        bobpos = np.where(~v.cap.is_mal)[0]
        qs = QS if loss == 'none' else [0.5]
        modes = MODES if loss == 'none' else ['chain']
        for q in qs:
            prot = V.protect_mask(v, q, seed)
            prot0 = prot[bobpos]
            for mode in modes:
                runs = {'h0': V.replay(v0.t_ms, v0.cap.is_mal, prot0, L0.get, mode),
                        'h1': V.replay(v.t_ms, v.cap.is_mal, prot, Lf.get, mode)}
                if La is not None:
                    runs['h1att'] = V.replay(v.t_ms, v.cap.is_mal, prot, La.get, mode, attack=True)
                for r, x in runs.items():
                    if x is None:
                        continue
                    for k in KEYS:
                        store[f'{tag}|{mode}|{q}|{r}|{k}'] = x[k]
                    store[f'{tag}|{mode}|{q}|{r}|dur'] = np.array([x['dur_s']])
        print(kind, name, loss, tag, f'{time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(fout, **store)


if __name__ == '__main__':
    loss = sys.argv[3] if len(sys.argv) > 3 else 'none'
    for n in sys.argv[2].split(','):
        evaluate(sys.argv[1], n, loss)
