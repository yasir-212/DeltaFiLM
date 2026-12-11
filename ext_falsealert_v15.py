"""v15: false alerts and realized FAR of the complete AP pipeline on REAL impostor-free traffic of an independent testbed
(Zenodo 14212401, ESP32-S2 sniffer, commercial devices). Frozen DeltaFiLM-C (seed 0, as in Table 6), frozen pipeline of
stream_v9 (alpha = 1%, A_op = 20 ms, warm-up 150 protected frames, fade-gated block alert) and the k_b already fixed on
the benchmark validation streams. Each of the 24 stations of the three recordings is replayed with only its own frames
(no impostor), chain maintenance, q in {0.75, 0.5, 0.25} (Bernoulli protection, fixed seed per station).
Usage: python ext_falsealert_v15.py shard nshard   ->  res/security/ext_falsealert_v15/<idx>.json"""
import os, sys, json, pickle, hashlib, time
import numpy as np
sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/work/extval')
import torch
torch.set_num_threads(1)
from dfv2 import features as F, stream as S
import stream_v7 as V7
import stream_v9 as V
import report_v10 as R10
import report_v9 as R9
W = '/home/claude/work'
OUT = f'{W}/res/security/ext_falsealert_v15'; os.makedirs(OUT, exist_ok=True)
QS = [0.75, 0.5, 0.25]


def main(shard, nshard, name='dfm6c'):
    caps, groups, counts, packs = pickle.load(open(f'{W}/res_ext/zenodo14212401/cache/packs.pkl', 'rb'))
    val = R10.load('val', name, 'none', 'v9')
    KB = {q: R9.choose_kb(val, 'chain', q)[0] for q in QS}
    sc = V7.load(name)
    for i, cap in enumerate(caps):
        if i % nshard != shard or os.path.isfile(f'{OUT}/{i}.json'):
            continue
        t0 = time.time()
        v0 = S.bob_only(F.PacketView(cap))
        seed = int(hashlib.sha1(cap.name.encode()).hexdigest()[:8], 16)
        res = dict(name=cap.name, frames=int(len(v0.cap)), span_h=float((v0.t_ms[-1] - v0.t_ms[0]) / 3.6e6), q={})
        L0 = V.LagScores(v0, sc) if len(v0.cap) > V.N0 * 2 else None
        for q in QS:
            if L0 is None:
                res['q'][str(q)] = None; continue
            prot = V.protect_mask(v0, q, seed)
            x = V.replay(v0.t_ms, v0.cap.is_mal, prot, L0.get, 'chain')
            if x is None:
                res['q'][str(q)] = None; continue
            d = x['dec'] & ~x['mal']; u = ~x['prot'] & ~x['mal']
            res['q'][str(q)] = dict(kb=KB[q], hours=x['dur_s'] / 3600, decisions=int(d.sum()), rejections=int(x['rej'][d].sum()),
                                    unprot=int(u.sum()), abst=int(x['fb'][u].sum()),
                                    false_alerts=V.onsets(V.alert(x, KB[q])[0]),
                                    false_alerts_plain=V.onsets(V.alert(x, KB[q], gated=False)[0]))
        json.dump(res, open(f'{OUT}/{i}.json', 'w'), indent=1)
        print(i, cap.name[-40:], res['frames'], f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
