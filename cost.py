"""Parameters, multiply-accumulates (Conv1d/Linear, forward hooks) and batch-1 CPU latency per single model.
Usage: python cost.py  (run when no other job is using the CPU)"""
import json, sys, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(1)
from dfv2 import models as M

CFG = json.load(open('/home/claude/work/final_config.json'))['methods']
out = {}
for m in ['dfm', 'dfm_csi', 'cnn', 'fcn', 'litenp', 'mlp', 'mlp_ctx']:
    sp = CFG[m]
    kw = dict(sp.get('kw', {}))
    if sp['arch'] in ('deltafilm', 'mlp') and sp.get('ctx') is not None:
        kw['cdim'] = len(sp['ctx'])
    if 'channels' in kw:
        kw['channels'] = tuple(kw['channels'])
    model = M.build(sp['arch'], **kw).eval()
    macs = [0]

    def hook(mod, inp, outp):
        if isinstance(mod, torch.nn.Conv1d):
            macs[0] += outp.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0]
        elif isinstance(mod, torch.nn.Linear):
            macs[0] += mod.in_features * mod.out_features * (outp.numel() // mod.out_features)
    hs = [mod.register_forward_hook(hook) for mod in model.modules() if isinstance(mod, (torch.nn.Conv1d, torch.nn.Linear))]
    cdim = kw.get('cdim', 5)
    x, c = torch.rand(1, 4, 51), torch.rand(1, cdim)
    with torch.no_grad():
        model(x, c)
    for h in hs:
        h.remove()
    with torch.no_grad():
        for _ in range(200):
            model(x, c)
        ts = []
        for _ in range(2000):
            t0 = time.perf_counter(); model(x, c); ts.append(time.perf_counter() - t0)
    out[m] = dict(params=M.n_params(model), macs=int(macs[0]), latency_us_median=float(np.median(ts) * 1e6))
    print(m, out[m], flush=True)
json.dump(out, open('/home/claude/work/res/cost.json', 'w'), indent=1)
