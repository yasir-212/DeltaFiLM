"""v19 analysis C (review item C6): dependence of the gated block flags on the impostor-free replays of the 28 real test
streams (DeltaFiLM-C, seed 0, stream_v9 replays): pooled lag-1 autocorrelation, share of 10-block windows with >= k
flagged blocks against the Bin(10, p_hat) value, the largest count reached and the validation-fixed k_b.
Output: res/analyses_v19_c.json"""
import sys, json
import numpy as np
from scipy.stats import binom
sys.path.insert(0, '/home/claude/work')
import report_v9 as R9, stream_v9 as V
out = {}
val = R9.load('val', 'dfm6c'); test = R9.load('test', 'dfm6c')
for key in [('anchored', 0.5, 'h0'), ('chain', 0.75, 'h0'), ('chain', 0.5, 'h0'), ('chain', 0.25, 'h0')]:
    X = test[key]; flags, counts = [], []
    for x in X.values():
        rj, fd = V.blocks(x, 10); f = (rj & ~fd).astype(float); flags.append(f)
        if len(f) >= 10:
            counts.append(np.convolve(f, np.ones(10), 'valid'))
    allf = np.concatenate(flags); p = float(allf.mean())
    num = sum(((f[1:] - p) * (f[:-1] - p)).sum() for f in flags); den = sum(((f - p) ** 2).sum() for f in flags)
    C = np.concatenate(counts)
    kb = R9.choose_kb(val, key[0], key[1])[0]
    out[f'{key[0]}|{key[1]}'] = dict(blocks=int(len(allf)), p_hat=p, lag1=float(num / den), kb=int(kb), max_count=int(C.max()),
                                     emp={k: float((C >= k).mean()) for k in range(1, 6)},
                                     binom={k: float(binom.sf(k - 1, 10, p)) for k in range(1, 6)})
    print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[f'{key[0]}|{key[1]}'].items() if k not in ('emp', 'binom')},
          {k: f"{out[f'{key[0]}|{key[1]}']['emp'][k]:.1e}/{out[f'{key[0]}|{key[1]}']['binom'][k]:.1e}" for k in (2, 3, 4)})
json.dump(out, open('/home/claude/work/res/analyses_v19_c.json', 'w'), indent=1)
