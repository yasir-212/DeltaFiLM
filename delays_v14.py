"""v14: per-stream alert delays under C2* (chain, q=0.5) for every detector replayed in closed loop (report_v10 rules).
Output res/security/delays_v14.json: {name: [delay_s or null per stream]}"""
import sys, json
import numpy as np
sys.path.insert(0, '/home/claude/work')
import stream_v10 as V
import report_v10 as R10
import report_v9 as R9
NAMES = ['dfm6c', 'dfm2i', 'mlp_ctx', 'dfm3_csi', 'cnn', 'fcn', 'litenp', 'neuralpred', 'npw_age', 'pearson']
out = {}
for n in NAMES:
    val = R10.load('val', n, 'none', 'v9'); test = R10.load('test', n, 'none', 'v9')
    if ('chain', 0.5, 'h1att') not in test:
        continue
    kb = R9.choose_kb(val, 'chain', 0.5)[0]
    dl = []
    for tag, x in sorted(test[('chain', 0.5, 'h1att')].items()):
        m = x['mal'].astype(bool)
        if not m.any():
            continue
        al = V.alert(x, kb)[0]
        dl.append(float(x['t'][np.argmax(al)] - x['t'][np.argmax(m)]) / 1e3 if al.any() else None)
    out[n] = dl
    print(n, kb, sum(d is not None for d in dl), len(dl), np.median([d for d in dl if d is not None]))
json.dump(out, open('/home/claude/work/res/security/delays_v14.json', 'w'), indent=1)
