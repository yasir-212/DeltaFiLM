"""v7: int8 deployment of DeltaFiLM-C. Each seed model is exported to ONNX with two outputs (score S and CSI term s^C)
and dynamically quantized to int8 weights (onnxruntime.quantization.quantize_dynamic). The evidence term is a softplus
evaluated after de-quantization, so S - s^C >= 0 -- the certificate's structural condition -- holds by construction.
'acc': test AUC (P_short, P_mixed), detection at 1%/5% FAR, certified floor, and the max |S - S_int8|.
'lat': single-core latency / throughput of fp32 vs int8 (run on an idle CPU). Output res/quant_v7.json"""
import json, sys, os, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import torch
torch.set_num_threads(1)
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnx
from dfv2 import models as M, dataset as DS, data as D, train as T, metrics as Mx
CFG = json.load(open('/home/claude/work/final_config.json'))['methods']
NAME = 'dfm6c'
TMP = '/home/claude/work/res/onnx_v7'; os.makedirs(TMP, exist_ok=True)
OUTF = '/home/claude/work/res/quant_v7.json'


class Two(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, rel, ctx):
        a, b = self.m.parts(rel, ctx)
        return a + b, a


def prepare(src, dst):
    """Graph preparation for the quantizer (no change of the function): Constant nodes and shared-weight Identity
    nodes become initializers, and Gemm weights with transB=1 are stored transposed."""
    from onnx import numpy_helper
    m = onnx.load(src); g = m.graph; inits = {i.name: i for i in g.initializer}; keep = []
    for n in g.node:
        if n.op_type == 'Constant' and n.attribute[0].name == 'value':
            g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(n.attribute[0].t), n.output[0]))
            inits[n.output[0]] = g.initializer[-1]; continue
        if n.op_type == 'Identity' and n.input[0] in inits:
            g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(inits[n.input[0]]), n.output[0]))
            inits[n.output[0]] = g.initializer[-1]; continue
        keep.append(n)
    del g.node[:]; g.node.extend(keep)
    for n in g.node:
        at = {a.name: a for a in n.attribute}
        if n.op_type == 'Gemm' and 'transB' in at and at['transB'].i == 1 and n.input[1] in inits:
            g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(inits[n.input[1]]).T.copy(), n.input[1] + '_T'))
            n.input[1] = n.input[1] + '_T'; at['transB'].i = 0
    onnx.save(m, dst)


def sessions(seed):
    sp = CFG[NAME]; kw = dict(sp.get('kw', {})); kw['cdim'] = len(sp['ctx'])
    m = M.build(sp['arch'], **kw); m.load_state_dict(torch.load(f'/home/claude/work/res/ckpt/HY/{NAME}_s{seed}.pt')); m.eval()
    f32 = f'{TMP}/{NAME}_s{seed}_fp32.onnx'; i8 = f'{TMP}/{NAME}_s{seed}_int8.onnx'
    if not os.path.isfile(f32):
        torch.onnx.export(Two(m).eval(), (torch.rand(2, 4, 51), torch.rand(2, 5)), f32, input_names=['rel', 'ctx'],
                          output_names=['s', 'sc'], opset_version=17, dynamo=False,
                          dynamic_axes={'rel': {0: 'b'}, 'ctx': {0: 'b'}, 's': {0: 'b'}, 'sc': {0: 'b'}})
    if not os.path.isfile(i8):
        pre = f32.replace('.onnx', '_pre.onnx'); prepare(f32, pre)
        quantize_dynamic(pre, i8, weight_type=QuantType.QInt8,
                         extra_options={'DefaultTensorType': onnx.TensorProto.FLOAT})
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; so.log_severity_level = 3
    mk = lambda p: ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
    return m, mk(f32), mk(i8), os.path.getsize(f32), os.path.getsize(i8)


def run(sess, d):
    rel = T.rel_tensor(torch.from_numpy(d['xr']), torch.from_numpy(d['xp'])).numpy()
    s, sc = sess.run(None, {'rel': rel, 'ctx': d['ctx'][:, :5].astype(np.float32)})
    return s.ravel(), sc.ravel()


def acc():
    S = [sessions(s) for s in range(5)]
    res = {'size_fp32_bytes': S[0][3], 'size_int8_bytes': S[0][4]}
    for proto in ('short', 'mixed'):
        per = {'fp32': [], 'int8': []}; pool = {k: [[], [], []] for k in per}; dmax = 0.0; neg = 0
        for s, dc, _ in D.test_files():
            d, _ = DS.build_test_file(s, dc, proto, seed=0)
            for k, idx in (('fp32', 1), ('int8', 2)):
                outs = [run(x[idx], d) for x in S]
                sc_ = np.mean([o[0] for o in outs], 0); c_ = np.mean([o[1] for o in outs], 0)
                per[k].append(Mx.auc(d['y'], sc_)); pool[k][0].append(d['y']); pool[k][1].append(sc_); pool[k][2].append(c_)
                if k == 'int8':
                    neg += int((sc_ - c_ < -1e-6).sum())
            dmax = max(dmax, float(np.abs(pool['fp32'][1][-1] - pool['int8'][1][-1]).max()))
        r = {'max_abs_score_diff': dmax, 'n_negative_evidence_int8': neg}
        for k in per:
            y = np.concatenate(pool[k][0]); sc_ = np.concatenate(pool[k][1]); c_ = np.concatenate(pool[k][2])
            L = sc_[y == 0]; thr = {a: np.quantile(L, 1 - a) for a in (0.01, 0.05)}
            r[k] = dict(auc=float(np.mean(per[k])), pd1=float((sc_[y == 1] > thr[0.01]).mean()),
                        pd5=float((sc_[y == 1] > thr[0.05]).mean()), floor1=float((c_[y == 1] > thr[0.01]).mean()))
        res[proto] = r; print(proto, r, flush=True)
    old = json.load(open(OUTF)) if os.path.isfile(OUTF) else {}
    old['acc'] = res; json.dump(old, open(OUTF, 'w'), indent=1)


def lat():
    _, f32, i8, _, _ = sessions(0)
    r = {}
    for tag, sess in (('fp32', f32), ('int8', i8)):
        r[tag] = {}
        for B in [1, 64]:
            feed = {'rel': np.random.rand(B, 4, 51).astype(np.float32), 'ctx': np.random.rand(B, 5).astype(np.float32)}
            for _ in range(50):
                sess.run(None, feed)
            n = max(300, 20000 // B); ts = []
            for _ in range(n):
                t0 = time.perf_counter(); sess.run(None, feed); ts.append(time.perf_counter() - t0)
            med = float(np.median(ts)); r[tag][B] = dict(batch_ms=med * 1e3, us_per_frame=med * 1e6 / B, frames_per_s=B / med)
        print(tag, r[tag], flush=True)
    old = json.load(open(OUTF)) if os.path.isfile(OUTF) else {}
    old['lat'] = r; json.dump(old, open(OUTF, 'w'), indent=1)


if __name__ == '__main__':
    {'acc': acc, 'lat': lat}[sys.argv[1]]()
