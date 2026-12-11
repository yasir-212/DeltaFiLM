"""Validation-only: clean and adaptive AUC of saved candidates on SHORT-age (5-15 ms) real validation pairs."""
import sys, os, json, glob, numpy as np, torch
CK = os.environ.get('CKSUB', 'val_v4')
sys.path.insert(0, '/home/claude/work'); torch.set_num_threads(2)
from dfv2 import dataset as DS, train as T, models as M
tr, va, vs = DS.build_train_val('HY', seed=0)
m = va['age'] < 15.0
vsh = {k: v[m] for k, v in va.items()}
CFG = json.load(open('/home/claude/work/final_config.json'))['methods']
V4 = {'cert_adv_d512': dict(dense=512), 'cert_adv': dict(dense=128), 'cert_aca': dict(dense=128), 'cert_rich': dict(dense=128, rich=16), 'cert_aca_adsel': dict(dense=128),
      'cert_rich_p2': dict(dense=128, rich=16), 'cert_noaca': dict(dense=128)}
def load(name, seed):
    if name.startswith('mlp_h'):
        H = {'mlp_h128': [128, 64], 'mlp_h256': [256, 128], 'mlp_h512': [512, 256], 'mlp_h3': [256, 256, 128]}[name]
        mo = M.build('mlp', cdim=5, use_ctx=True, hidden=H); mo.load_state_dict(torch.load(f'res/ckpt/{CK}/{name}_s{seed}.pt')); return mo.eval(), [0,1,2,3,4]
    if name in ('dfm4_adv', 'dfm4_r', 'dfm_adv_d256', 'dfm_adv_d512'):
        mo = M.build('deltafilm', cdim=5, ctx_mode='split', dense={'dfm_adv_d256': 256, 'dfm_adv_d512': 512}.get(name, 128)); mo.load_state_dict(torch.load(f'res/ckpt/{CK}/{name}_s{seed}.pt')); return mo.eval(), [0,1,2,3,4]
    if name in V4:
        mo = M.build('certfilm', cdim=5, **V4[name]); mo.load_state_dict(torch.load(f'res/ckpt/{CK}/{name}_s{seed}.pt')); return mo.eval(), [0,1,2,3,4]
    sp = CFG[name]; kw = dict(sp.get('kw', {}))
    if sp['arch'] in ('deltafilm', 'mlp') and sp.get('ctx') is not None: kw['cdim'] = len(sp['ctx'])
    mo = M.build(sp['arch'], **kw); mo.load_state_dict(torch.load(f'res/ckpt/HY/{name}_s{seed}.pt')); return mo.eval(), sp.get('ctx')
for name in sys.argv[1].split(','):
    for seed in (0, 1):
        try: mo, ctx = load(name, seed)
        except FileNotFoundError: continue
        c = T.per_file_auc(vsh, T.predict(mo, vsh, ctx))
        a = T.per_file_auc(vsh, T.adaptive_scores(mo, vsh, ctx, K=96)) if ctx and len(ctx) == 5 else c
        print(name, seed, round(c, 4), round(a, 4), flush=True)
