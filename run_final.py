"""Final runs: train each method x seed on the training captures (validation-only model selection), then score
validation sets and all 28 test files under every protocol. Scores are written to res/scores/ so that every
number in the paper is recomputed from saved scores by analyze.py.

Usage: python run_final.py <regime> <worker> <n_workers> <method[,method...]> <seeds e.g. 0-4>
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(2)
from dfv2 import dataset as DS, train as T, data as D

regime, wid, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
methods = sys.argv[4].split(',')
a, b = sys.argv[5].split('-')
seeds = list(range(int(a), int(b) + 1))
CFG = json.load(open('/home/claude/work/final_config.json'))
OUT = f'/home/claude/work/res/scores/{regime}'
CK = f'/home/claude/work/res/ckpt/{regime}'
os.makedirs(OUT, exist_ok=True); os.makedirs(CK, exist_ok=True)
PROTOCOLS = ['short', 'mixed', 'legacy', 'wide']

jobs = [(m, s) for m in methods for s in seeds]
jobs = [j for i, j in enumerate(jobs) if i % nw == wid]
_data = {}
def get_data():
    if regime not in _data:
        _data[regime] = DS.build_train_val(regime, seed=0)
    return _data[regime]

_tests = {}
def get_test(proto):
    if proto not in _tests:  # built lazily so ablation-only processes never build the large 'wide' packs
        _tests[proto] = {f'{s}_{d}': DS.build_test_file(s, d, proto, seed=0)[0] for s, d, _ in D.test_files()}
    return _tests[proto]

for m, seed in jobs:
    spec = CFG['methods'][m]
    tag = f'{m}_s{seed}'
    fout = f'{OUT}/{tag}.npz'
    if os.path.isfile(fout):
        print('skip', tag); continue
    tr, va, vs = get_data()
    sel = va if regime == 'AW' else vs
    t0 = time.time()
    model, info = T.fit(spec['arch'], spec.get('kw', {}), tr, sel, ctx_cols=spec.get('ctx'), seed=seed,
                        lr=spec.get('lr', 1e-3), loss=spec.get('loss', 'bce'), noise=spec.get('noise', 0.0),
                        epochs=spec.get('epochs', 40), patience=spec.get('patience', 6),
                        max_steps_per_epoch=spec.get('max_steps'), forge_p=spec.get('forge_p', 0.0),
                        robust_select=spec.get('robust', False), forge_worst=spec.get('worst', 0), aux_csi=spec.get('aux', 0.0))
    torch.save(model.state_dict(), f'{CK}/{tag}.pt')
    res = {'val_real': T.predict(model, va, spec.get('ctx')), 'val_sur': T.predict(model, vs, spec.get('ctx'))}
    protos = PROTOCOLS if m in ('dfm', 'dfm_csi', 'cnn', 'mlp', 'mlp_ctx', 'litenp', 'dfm3', 'dfm3_csi', 'mlp_ctx_aca', 'dfm4', 'dfm5', 'dfm5c', 'mlp_ctx_adv', 'dfm6c', 'mlp6c') else ['short', 'mixed', 'legacy']
    for p in protos:
        for k, d in get_test(p).items():
            res[f'{p}|{k}'] = T.predict(model, d, spec.get('ctx'))
    np.savez_compressed(fout, **res)
    json.dump({**info, 'hist': info['hist'], 'train_sec': time.time() - t0}, open(f'{OUT}/{tag}.json', 'w'))
    print(tag, 'val', round(info['best_val'], 4), 'ep', info['epochs'], f'{time.time() - t0:.0f}s', flush=True)
