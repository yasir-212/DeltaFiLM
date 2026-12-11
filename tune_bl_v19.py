"""v19 design study for the PUBLISHED baselines on VALIDATION data only (no test file is built or scored).
Purpose: give the re-implemented published detectors the same kind of variant search on real validation pairs
(S2-S4 impostor frames of the training captures) that selected DeltaFiLM-C and Pair-MLP-C (val_v3/v4/v4_cap/v5/v21).
Criterion (as for our certified variants): mean over seeds of the mean of the per-file clean AUC on real validation pairs
for mixed ages (5-100 ms) and short ages (5-15 ms). The baselines read no power evidence, so clean = attacked = floor.
Variants fixed before any run (published configuration first). Log: res/val_v19_bl.csv
Usage: NTH=1 python tune_bl_v19.py <variant[,variant]> <seeds e.g. 0-1>"""
import os, sys, time, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get('NTH', '1')))
from dfv2 import dataset as DS, train as T, models as M

V = {
    # CNN-Siamese (Guo et al. 2025): published = 2 conv (16, 32), 32-d embedding, contrastive loss
    'cnn_pub': dict(arch='cnn', kw=dict(channels=[16, 32], embed=32), loss='contrastive'),
    'cnn_w2': dict(arch='cnn', kw=dict(channels=[32, 64], embed=32), loss='contrastive'),
    'cnn_w2e64': dict(arch='cnn', kw=dict(channels=[32, 64], embed=64), loss='contrastive'),
    'cnn_w4e64': dict(arch='cnn', kw=dict(channels=[64, 128], embed=64), loss='contrastive'),
    'cnn_bce': dict(arch='cnn', kw=dict(channels=[16, 32], embed=32), loss='bce'),
    # FCN-Siamese (Zhang et al. 2025): published = 3 conv (128, 256, 128), kernels 8/5/3, GAP, contrastive
    'fcn_pub': dict(arch='fcn', kw=dict(), loss='contrastive'),
    'fcn_half': dict(arch='fcn', kw=dict(channels=[64, 128, 64]), loss='contrastive'),
    'fcn_bce': dict(arch='fcn', kw=dict(), loss='bce'),
    # LiteNP-Net (Guo et al. 2026): published latent rank 8
    'litenp_pub': dict(arch='litenp', kw=dict(latent=8), loss='bce'),
    'litenp_l16': dict(arch='litenp', kw=dict(latent=16), loss='bce'),
    'litenp_l32': dict(arch='litenp', kw=dict(latent=32), loss='bce'),
}
if __name__ == '__main__':
    tr, va, vs = DS.build_train_val('HY', seed=0)
    vsh = {k: v[va['age'] < 15.0] for k, v in va.items()}
    out = '/home/claude/work/res/val_v19_bl.csv'
    os.makedirs('/home/claude/work/res/ckpt/val_v19', exist_ok=True)
    names = sys.argv[1].split(','); a, b = map(int, sys.argv[2].split('-'))
    for name in names:
        for seed in range(a, b + 1):
            done = pd.read_csv(out) if os.path.isfile(out) else pd.DataFrame(columns=['variant', 'seed'])
            if ((done['variant'] == name) & (done['seed'] == seed)).any():
                continue
            t0 = time.time(); sp = V[name]
            model, info = T.fit(sp['arch'], sp['kw'], tr, vs, seed=seed, loss=sp['loss'], max_steps_per_epoch=120)
            torch.save(model.state_dict(), f'/home/claude/work/res/ckpt/val_v19/{name}_s{seed}.pt')
            r = dict(variant=name, seed=seed, params=M.n_params(model), epochs=info['epochs'])
            for tag, d in (('mix', va), ('short', vsh)):
                r[f'{tag}_clean'] = T.per_file_auc(d, T.predict(model, d, None))
            r['crit'] = 0.5 * (r['mix_clean'] + r['short_clean'])
            r['sec'] = time.time() - t0
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            old = pd.read_csv(out) if os.path.isfile(out) else pd.DataFrame()
            pd.concat([old, pd.DataFrame([r])]).to_csv(out, index=False)
