"""prototype on synthetic VALIDATION sessions (fresh seeds 400_000+): plain vs fade-gated block alert, anchored/chain, q."""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from dfv2 import synth as Syn, features as F, stream as S
import syn_v7 as Y
import stream_v9 as V
DUR = float(os.environ.get('DUR', '600'))
m, c = Y.load('dfm6c')[0]; sc = S.StreamScorer(m, c)
out = {}
for env in (1, 2, 3, 4):
    t0 = time.time()
    cap = Syn.make_capture(f'val9_{env}', env, 0.12, DUR, 400_000 + 100 * env, 'A', mallory=False)
    v = F.PacketView(cap); L = V.LagScores(v, sc)
    for q in (1.0, 0.5):
        prot = V.protect_mask(v, q, 7 + env)
        for mode in ('anchored', 'chain'):
            x = V.replay(v.t_ms, v.cap.is_mal, prot, L.get, mode)
            if q == 1.0 and mode == 'chain':
                continue
            if q == 1.0:   # no unprotected legit frames: score every frame as a stand-in for an unprotected one
                x = V.replay(v.t_ms, v.cap.is_mal, V.protect_mask(v, 0.5, 7 + env), L.get, mode)
            key = f'{mode}|{q}'
            res = dict(far=float(x['rej'][x['dec']].mean()), fb=float(x['fb'][~x['prot']].mean()), hours=x['dur_s'] / 3600)
            for g in (False, True):
                for k in range(3, 11):
                    al, fr = V.alert(x, k, gated=g)
                    res[f'{"gated" if g else "plain"}_k{k}'] = V.onsets(al)
                res[f'{"gated" if g else "plain"}_flag'] = fr
            out.setdefault(key, []).append(res)
    print(env, f'{time.time()-t0:.0f}s', flush=True)
for key, rows in out.items():
    H = sum(r['hours'] for r in rows)
    print(key, 'FAR %.4f fb %.3f hours %.2f' % (np.mean([r['far'] for r in rows]), np.mean([r['fb'] for r in rows]), H),
          'plain flag %.3f' % np.mean([r['plain_flag'] for r in rows]), 'gated flag %.3f' % np.mean([r['gated_flag'] for r in rows]))
    for g in ('plain', 'gated'):
        print('  ', g, {k: sum(r[f'{g}_k{k}'] for r in rows) for k in range(3, 11)})
json.dump(out, open('/home/claude/work/res/syn/proto_v9.json', 'w'), indent=1)
