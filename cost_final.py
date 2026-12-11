"""Cost of single models: parameters, MACs (Conv1d/Linear hooks), batch-1 latency in eager PyTorch and in ONNX Runtime
(1 intra-op thread). Run when no other job uses the CPU. Usage: python cost_v3.py"""
import json, sys, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(1)
import onnxruntime as ort
from dfv2 import models as M

CFG = json.load(open('/home/claude/work/final_config.json'))['methods']


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, rel, ctx):
        return self.m(rel, ctx)


out = {}
for name in ['dfm5', 'dfm6c', 'mlp6c', 'mlp_ctx_adv', 'dfm3_csi', 'mlp_ctx_aca', 'cnn', 'fcn', 'litenp', 'mlp']:
    sp = CFG[name]
    kw = dict(sp.get('kw', {}))
    if sp['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and sp.get('ctx') is not None:
        kw['cdim'] = len(sp['ctx'])
    if 'channels' in kw:
        kw['channels'] = tuple(kw['channels'])
    model = M.build(sp['arch'], **kw).eval()
    cdim = kw.get('cdim', 5)
    x, c = torch.rand(1, 4, 51), torch.rand(1, cdim)
    macs = [0]

    def hook(mod, i, o):
        if isinstance(mod, torch.nn.Conv1d):
            macs[0] += o.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0]
        elif isinstance(mod, torch.nn.Linear):
            macs[0] += mod.in_features * mod.out_features * (o.numel() // mod.out_features)
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear))]
    with torch.no_grad():
        model(x, c)
    for h in hs:
        h.remove()

    def bench(fn, n=3000):
        for _ in range(300):
            fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        return float(np.median(ts) * 1e6)
    with torch.no_grad():
        eager = bench(lambda: model(x, c))
    path = f'/tmp/{name}.onnx'
    torch.onnx.export(Wrap(model).eval(), (x, c), path, input_names=['rel', 'ctx'], output_names=['s'], opset_version=17, dynamo=False)
    model.eval()  # export restores the wrapper's mode; keep inference mode for the agreement check
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    feeds = {'rel': x.numpy(), 'ctx': c.numpy()}
    feeds = {k: v for k, v in feeds.items() if k in {i.name for i in sess.get_inputs()}}
    onnx_us = bench(lambda: sess.run(None, feeds))
    # numerical agreement between eager and ONNX
    with torch.no_grad():
        diff = float(abs(model(x, c).numpy() - sess.run(None, feeds)[0]).max())
    out[name] = dict(params=M.n_params(model), macs=int(macs[0]), eager_us=eager, onnx_us=onnx_us, max_abs_diff=diff)
    print(name, out[name], flush=True)
json.dump(out, open('/home/claude/work/res/cost_final.json', 'w'), indent=1)
