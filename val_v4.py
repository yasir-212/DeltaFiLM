"""v4 design experiments on VALIDATION data only (no test file is built or scored).
Trains candidate variants on the HY training pairs (checkpoint selection on surrogate validation pairs, as in the
final pipeline) and reports, on the REAL validation pairs (S2-S4, real impostor frames), the clean AUC, the AUC under
random power forging (training-style C2), and under detector-adaptive power matching.
Usage: python val_v4.py <variant[,variant]> <seeds e.g. 0-1>     (variant 'load:<method>' evaluates a saved checkpoint)
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(2)
from dfv2 import dataset as DS, train as T, models as M

V = {
    'cert_aca_adsel': dict(arch='certfilm', kw=dict(dense=128), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive'),
    'cert_aca': dict(arch='certfilm', kw=dict(dense=128), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust=True),
    'cert_noaca': dict(arch='certfilm', kw=dict(dense=128), ctx=[0, 1, 2, 3, 4], forge_p=0.0, robust=False),
    'cert_aca_p8': dict(arch='certfilm', kw=dict(dense=128), ctx=[0, 1, 2, 3, 4], forge_p=0.8, robust='adaptive'),
    'cert_rich': dict(arch='certfilm', kw=dict(dense=128, rich=16), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive'),
    'cert_rich_p2': dict(arch='certfilm', kw=dict(dense=128, rich=16), ctx=[0, 1, 2, 3, 4], forge_p=0.2, robust='adaptive'),
    'dfm4_adv': dict(arch='deltafilm', kw=dict(ctx_mode='split', dense=128), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'cert_adv': dict(arch='certfilm', kw=dict(dense=128), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'dfm4_r': dict(arch='deltafilm', kw=dict(ctx_mode='split', dense=128), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust=True),
    'dfm_adv_d256': dict(arch='deltafilm', kw=dict(ctx_mode='split', dense=256), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'dfm_adv_d512': dict(arch='deltafilm', kw=dict(ctx_mode='split', dense=512), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'cert_adv_d512': dict(arch='certfilm', kw=dict(dense=512), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'mlp_h128': dict(arch='mlp', kw=dict(use_ctx=True, hidden=[128, 64]), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'mlp_h256': dict(arch='mlp', kw=dict(use_ctx=True, hidden=[256, 128]), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'mlp_h512': dict(arch='mlp', kw=dict(use_ctx=True, hidden=[512, 256]), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'mlp_h3': dict(arch='mlp', kw=dict(use_ctx=True, hidden=[256, 256, 128]), ctx=[0, 1, 2, 3, 4], forge_p=0.5, robust='adaptive', worst=8),
    'film_nsnr': dict(arch='deltafilm', kw=dict(ctx_mode='film', dense=128, film_hidden=32), ctx=[0, 1], forge_p=0.0, robust=False),
}
CFG = json.load(open('/home/claude/work/final_config.json'))['methods']
tr, va, vs = DS.build_train_val('HY', seed=0)
names = sys.argv[1].split(',')
a, b = sys.argv[2].split('-')
rows = []
out = os.environ.get('VALOUT', '/home/claude/work/res/val_v4.csv')
CK_SUB = os.environ.get('CKSUB', 'val_v4')
for name in names:
    for seed in range(int(a), int(b) + 1):
        t0 = time.time()
        if name.startswith('load:'):
            m = name[5:]
            sp = CFG[m]
            kw = dict(sp.get('kw', {}))
            if sp['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and sp.get('ctx') is not None:
                kw['cdim'] = len(sp['ctx'])
            model = M.build(sp['arch'], **kw)
            model.load_state_dict(torch.load(f'/home/claude/work/res/ckpt/HY/{m}_s{seed}.pt'))
            model.eval(); ctx = sp.get('ctx'); info = {'best_val': np.nan, 'epochs': np.nan}
        else:
            sp = V[name]
            model, info = T.fit(sp['arch'], sp['kw'], tr, vs, ctx_cols=sp['ctx'], seed=seed, forge_p=sp['forge_p'],
                                max_steps_per_epoch=int(os.environ['MAXSTEPS']) if os.environ.get('MAXSTEPS') else None,
                                robust_select=sp['robust'], forge_worst=sp.get('worst', 0))
            ctx = sp['ctx']
            os.makedirs(f'/home/claude/work/res/ckpt/{CK_SUB}', exist_ok=True)
            torch.save(model.state_dict(), f'/home/claude/work/res/ckpt/{CK_SUB}/{name}_s{seed}.pt')
        clean = T.per_file_auc(va, T.predict(model, va, ctx))
        forged = T.per_file_auc(va, T.predict(model, T.forged_copy(va), ctx)) if ctx and len(ctx) == 5 else clean
        adapt = T.per_file_auc(va, T.adaptive_scores(model, va, ctx, K=96)) if ctx and len(ctx) == 5 else clean
        r = dict(variant=name, seed=seed, val_clean=clean, val_forged=forged, val_adaptive=adapt,
                 sel_val=info['best_val'], epochs=info['epochs'], params=M.n_params(model), sec=time.time() - t0)
        print(r, flush=True)
        rows.append(r)
        old = pd.read_csv(out) if os.path.isfile(out) else pd.DataFrame()
        pd.concat([old, pd.DataFrame([r])]).to_csv(out, index=False)
