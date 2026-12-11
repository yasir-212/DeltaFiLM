"""Resumable driver for the FROZEN runner (extval/run_extval.py), for machines that restart or cap command time.

It changes no rule and no number: it imports the frozen functions, caches their per-stream outputs on disk
(score vectors, attacked scores, certified floors, transferred thresholds, Arm-B checkpoints), and finally calls the
frozen evaluate() and summarise() exactly as run_extval.main() does, with the cached values returned in place of
recomputation. Run it repeatedly until it prints DONE:

  python3 extval/run_chunked.py --data <dir> --tag <name> [--budget 480]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import run_extval as R  # noqa: E402  (frozen)
import load_multitx as L  # noqa: E402  (frozen)
import torch  # noqa: E402

T0 = time.time()
ORIG = dict(score=R.ens_score, adapt=R.ens_adaptive, cert=R.ens_cert_floor)
IDS = {}       # id(pack) -> stream name ; id(model list) -> (model-set tag, method)
CACHE = None   # cache directory


def key(kind, o, d):
    if id(d) not in IDS or id(o) not in IDS:
        return None
    tag, m = IDS[id(o)]
    proto, name = IDS[id(d)]
    h = hashlib.sha1(name.encode()).hexdigest()[:12]
    return os.path.join(CACHE, f'{tag}_{proto}_{h}_{m}_{kind}.npy')


def cached(kind, fn):
    def wrap(o, d, *a, **k):
        p = key(kind, o, d)
        if p is not None and os.path.isfile(p):
            return np.load(p)
        v = fn(o, d, *a, **k)
        if p is not None:
            np.save(p, np.asarray(v))
        return v
    return wrap


R.ens_score = cached('s', ORIG['score'])
R.ens_adaptive = cached('sa', ORIG['adapt'])
R.ens_cert_floor = cached('F', ORIG['cert'])


def out_of_time(budget):
    return time.time() - T0 > budget


def main(root, tag, budget):
    global CACHE
    out = os.path.join(R.WORK, 'res_ext', tag)
    CACHE = os.path.join(out, 'cache')
    os.makedirs(CACHE, exist_ok=True)
    pk = os.path.join(CACHE, 'packs.pkl')
    if os.path.isfile(pk):
        caps, groups, counts, packs = pickle.load(open(pk, 'rb'))
    else:
        recs, counts = L.load_recordings(root)
        caps, groups = [], {}
        for r in recs:
            for c in L.streams(r):
                caps.append(c)
                groups[c.name] = r['group']
        counts = dict(counts, streams=len(caps), groups=len(set(groups.values())))
        packs = {}
        for proto in ('mixed', 'short'):
            p = R.build_packs(caps, proto)
            counts[f'pairs_{proto}'] = {k: [int((v['y'] == 0).sum()), int((v['y'] == 1).sum())] for k, v in p.items()}
            if proto == 'mixed':
                low = [c for c in caps if c.name not in p]
                if low:
                    p.update(R.build_packs(low, 'wide'))
            packs[proto] = p
        pickle.dump((caps, groups, counts, packs), open(pk, 'wb'))
        print('packs built', {k: len(v) for k, v in packs.items()}, flush=True)
    print('counts', {k: v for k, v in counts.items() if not k.startswith('pairs')}, flush=True)
    sp = R.split_groups(groups.values())
    for proto, p in packs.items():
        for name, d in p.items():
            IDS[id(d)] = (proto, name)
    models = {n: (None if n == 'pearson' else [R.load_model(n, k) for k in range(5)]) for n in R.METHODS}
    for n, o in models.items():
        IDS[id(o)] = ('A', n)
    todo = 0
    # ---- Arm A warm-up: per stream, per detector (same calls evaluate() makes)
    for proto in ('mixed', 'short'):
        for name, d in packs[proto].items():
            for n, o in models.items():
                if out_of_time(budget):
                    print('PARTIAL (time budget)'); return
                R.ens_score(o, d)
                if n not in R.POWER_FREE:
                    R.ens_adaptive(o, d)
                if n == 'dfm6c':
                    R.ens_cert_floor(o, d)
            print(f'  A {proto} {name[:60]} cached ({time.time() - T0:.0f}s)', flush=True)
        tp = os.path.join(CACHE, f't1_{proto}.pkl')
        if not os.path.isfile(tp):
            if out_of_time(budget * 0.6):
                print('PARTIAL (time budget before T1)'); return
            pickle.dump(R.transferred_thresholds(models, proto), open(tp, 'wb'))
    # ---- Arm B: frozen recipes re-trained on the external train group(s)
    mb = None
    if sp is not None:
        trp = os.path.join(CACHE, 'trainB.pkl')
        if not os.path.isfile(trp):
            trc = [c for c in caps if groups[c.name] in sp['train']]
            vac = [c for c in caps if groups[c.name] in sp['val']]
            tr, _, _ = R.build_train_val_ext(trc)
            _, va_real, vs = R.build_train_val_ext(vac)
            pickle.dump((tr, vs), open(trp, 'wb'))
        tr, vs = pickle.load(open(trp, 'rb'))
        ck = os.path.join(out, 'ckpt_B')
        mb = {'pearson': None}
        for n in R.METHODS[1:]:
            lst = []
            for s in range(3):
                f = os.path.join(ck, f'{n}_s{s}.pt')
                if os.path.isfile(f):
                    lst.append(R.load_model(n, s, ck=ck))
                else:
                    if out_of_time(budget * 0.5):
                        print('PARTIAL (time budget before training)', n, s); return
                    t1 = time.time()
                    m, c = R.train_ext(n, tr, vs, s, ck)
                    m.eval()
                    lst.append((m, c))
                    print(f'  trained {n} s{s} ({time.time() - t1:.0f}s)', flush=True)
            mb[n] = lst
        for n, o in mb.items():
            IDS[id(o)] = ('B', n)
        for name, d in packs['mixed'].items():
            if groups[name] not in sp['test']:
                continue
            for n, o in mb.items():
                if out_of_time(budget):
                    print('PARTIAL (time budget)'); return
                R.ens_score(o, d)
                if n not in R.POWER_FREE:
                    R.ens_adaptive(o, d)
                if n == 'dfm6c':
                    R.ens_cert_floor(o, d)
            print(f'  B mixed {name[:60]} cached ({time.time() - T0:.0f}s)', flush=True)
    # ---- final assembly with the frozen evaluate()/summarise(), in run_extval.main() order
    rows = []
    for proto in ('mixed', 'short'):
        thr = pickle.load(open(os.path.join(CACHE, f't1_{proto}.pkl'), 'rb'))
        rows += R.evaluate(models, packs[proto], groups, 'A', proto, thr)
        if sp is not None:
            rows += R.evaluate(models, {k: v for k, v in packs[proto].items() if groups[k] in sp['test']}, groups,
                               'A_test', proto, thr)
        if mb is not None and proto == 'mixed':
            rows += R.evaluate(mb, {k: v for k, v in packs[proto].items() if groups[k] in sp['test']}, groups, 'B', proto)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'streams.csv'), index=False)
    counts['arm_B'] = 'run' if sp is not None else 'not run (fewer than 3 groups)'
    counts['split'] = {k: sorted(v) for k, v in sp.items()} if sp else None
    json.dump(counts, open(os.path.join(out, 'counts.json'), 'w'), indent=1, default=str)
    R.summarise(pd.DataFrame(rows), out)
    print('DONE', out, f'{time.time() - T0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--budget', type=float, default=480)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('NTH', '2')))
    main(a.data, a.tag, a.budget)
