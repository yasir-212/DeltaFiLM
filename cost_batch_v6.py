"""Batched verification throughput on ONE CPU core (ONNX Runtime, 1 intra-op thread): frames per second when an AP
verifies the frames of many stations in batches of B. Run when no other job uses the CPU. Output res/cost_batch_v6.json"""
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
for name in ['dfm6c', 'dfm5', 'mlp6c', 'cnn']:
    sp = CFG[name]; kw = dict(sp.get('kw', {}))
    if sp['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and sp.get('ctx') is not None:
        kw['cdim'] = len(sp['ctx'])
    if 'channels' in kw:
        kw['channels'] = tuple(kw['channels'])
    model = M.build(sp['arch'], **kw).eval(); cdim = kw.get('cdim', 5)
    path = f'/tmp/{name}_dyn.onnx'
    torch.onnx.export(Wrap(model).eval(), (torch.rand(2, 4, 51), torch.rand(2, cdim)), path, input_names=['rel', 'ctx'],
                      output_names=['s'], opset_version=17, dynamo=False,
                      dynamic_axes={'rel': {0: 'b'}, 'ctx': {0: 'b'}, 's': {0: 'b'}})
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    r = {}
    for B in [1, 16, 64, 256]:
        feed = {'rel': np.random.rand(B, 4, 51).astype(np.float32), 'ctx': np.random.rand(B, cdim).astype(np.float32)}
        names = {i.name for i in sess.get_inputs()}
        feed = {k: v for k, v in feed.items() if k in names}
        for _ in range(50):
            sess.run(None, feed)
        n = max(200, 20000 // B); ts = []
        for _ in range(n):
            t0 = time.perf_counter(); sess.run(None, feed); ts.append(time.perf_counter() - t0)
        med = float(np.median(ts))
        r[B] = dict(batch_ms=med * 1e3, us_per_frame=med * 1e6 / B, frames_per_s=B / med)
    out[name] = r; print(name, {b: round(v['frames_per_s']) for b, v in r.items()}, flush=True)
json.dump(out, open('/home/claude/work/res/cost_batch_v6.json', 'w'), indent=1)
