"""v5 design study on VALIDATION data only (no test file is built or scored): certified-fusion variants.
Reports on real validation pairs (S2-S4), for mixed ages (5-100 ms) and short ages (5-15 ms): clean AUC, AUC under the
detector-adaptive power attack (K=96), and the certified AUC floor (Corollary 1; certified models only).
Usage: python val_v5.py <variant[,variant]> <seeds e.g. 0-1>"""
import os, sys, time, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(2)
from dfv2 import dataset as DS, train as T, models as M
C5 = [0, 1, 2, 3, 4]
V = {
    'cert_aux': dict(arch='certfilm', kw=dict(dense=128), aux=1.0, robust='adaptive'),
    'cert_aux_cs': dict(arch='certfilm', kw=dict(dense=128), aux=1.0, robust='cert'),
    'cert_aux05_cs': dict(arch='certfilm', kw=dict(dense=128), aux=0.5, robust='cert'),
    'certmlp_aux_cs': dict(arch='certmlp', kw=dict(hidden=[256, 256, 128]), aux=1.0, robust='cert'),
}
LOAD = {'cert_adv': ('val_v4', 'certfilm', dict(dense=128), C5), 'dfm3_csi': ('HY', None, None, None),
        'mlp_ctx_adv': ('HY', None, None, None), 'dfm5': ('HY', None, None, None)}
CFG = json.load(open('/home/claude/work/final_config.json'))['methods']
tr, va, vs = DS.build_train_val('HY', seed=0)
vsh = {k: v[va['age'] < 15.0] for k, v in va.items()}
out = '/home/claude/work/res/val_v5.csv'
names = sys.argv[1].split(','); a, b = map(int, sys.argv[2].split('-'))
for name in names:
    for seed in range(a, b + 1):
        t0 = time.time()
        if name in V:
            sp = V[name]
            model, info = T.fit(sp['arch'], sp['kw'], tr, vs, ctx_cols=C5, seed=seed, forge_p=0.5, max_steps_per_epoch=120,
                                robust_select=sp['robust'], forge_worst=8, aux_csi=sp['aux'])
            os.makedirs('/home/claude/work/res/ckpt/val_v5', exist_ok=True)
            torch.save(model.state_dict(), f'/home/claude/work/res/ckpt/val_v5/{name}_s{seed}.pt'); ctx = C5
        else:
            sub, arch, kw, ctx = LOAD[name]
            if arch is None:
                sp = CFG[name]; arch = sp['arch']; kw = dict(sp.get('kw', {})); ctx = sp.get('ctx')
                kw = {k: v for k, v in kw.items()}
            if ctx is not None and arch in ('deltafilm', 'mlp', 'certfilm', 'certmlp'):
                kw['cdim'] = len(ctx)
            model = M.build(arch, **kw)
            model.load_state_dict(torch.load(f'/home/claude/work/res/ckpt/{sub}/{name}_s{seed}.pt')); model.eval()
        r = dict(variant=name, seed=seed, params=M.n_params(model))
        for tag, d in (('mix', va), ('short', vsh)):
            r[f'{tag}_clean'] = T.per_file_auc(d, T.predict(model, d, ctx))
            r[f'{tag}_adapt'] = T.per_file_auc(d, T.adaptive_scores(model, d, ctx, K=96)) if ctx and len(ctx) == 5 else r[f'{tag}_clean']
            r[f'{tag}_floor'] = T.cert_floor_auc(model, d, ctx) if hasattr(model, 'parts') else (r[f'{tag}_clean'] if not ctx or len(ctx) < 5 else np.nan)
        r['sec'] = time.time() - t0
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        old = pd.read_csv(out) if os.path.isfile(out) else pd.DataFrame()
        pd.concat([old, pd.DataFrame([r])]).to_csv(out, index=False)
