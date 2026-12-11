"""v8: end-to-end AP processing cost and multi-station scalability (single x86 core).
N stations (N in 1..512) replay real test streams (cycled over the 28 captures, random start offsets), merged by
arrival time. The AP loop does, per frame: min-max amplitude, station-state lookup, pair tensor, ONNX scoring of
DeltaFiLM-C (fp32; frames that arrive within the same 2 ms window are scored as one batch), the anchored-mode decision,
the reference update on verified frames, online recalibration bookkeeping (score history of the last 500 verified
frames, conformal quantile every 100), and the block-alert update. Reported: processing time per frame (all included),
the offered frame rate, and the CPU load = processing time / real time. Output res/ap_bench_v8.json"""
import sys, os, json, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import onnxruntime as ort
from dfv2 import data as D, features as F
RE, RC = 0.1, 10.0
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1; so.log_severity_level = 3
SESS = ort.InferenceSession('/home/claude/work/res/onnx_v7/dfm6c_s0_fp32.onnx', so, providers=['CPUExecutionProvider'])
STREAMS = []
for s, d, _ in D.test_files():
    v = F.PacketView(D.test_capture(s, d))
    STREAMS.append(dict(t=v.t_ms.astype(np.float64), h=np.abs(v.cap.csi).astype(np.float32), snr=v.snr.astype(np.float32),
                        rssi=v.rssi.astype(np.float32), mal=v.cap.is_mal.copy()))


class Station:
    __slots__ = ('x', 'snr', 'rssi', 't', 'hist', 'nver', 'tau', 'rej', 'blocks', 'alert')

    def __init__(self):
        self.x = None; self.hist = []; self.nver = 0; self.tau = np.inf; self.rej = []; self.blocks = []; self.alert = False


def run(N, horizon_ms=20000.0, win_ms=2.0, seed=0):
    rng = np.random.default_rng(seed)
    ev = []
    for k in range(N):
        st = STREAMS[k % len(STREAMS)]; off = rng.uniform(0, max(0.0, st['t'][-1] - st['t'][0] - horizon_ms - 1))
        m = (st['t'] - st['t'][0] >= off) & (st['t'] - st['t'][0] < off + horizon_ms)
        idx = np.where(m)[0]
        ev.append(np.stack([st['t'][idx] - st['t'][0] - off, np.full(len(idx), k), idx], 1))
    ev = np.concatenate(ev); ev = ev[np.argsort(ev[:, 0], kind='stable')]
    sta = [Station() for _ in range(N)]
    t0 = time.perf_counter(); i = 0; n = len(ev); nbatch = 0
    while i < n:
        j = i
        while j < n and ev[j, 0] < ev[i, 0] + win_ms:
            j += 1
        rel, ctx, who = [], [], []
        for e in ev[i:j]:
            k, f = int(e[1]), int(e[2]); st = STREAMS[k % len(STREAMS)]; s_ = sta[k]
            h = st['h'][f]; lo, hi = h.min(), h.max(); x = (h - lo) / (hi - lo + 1e-12)
            if s_.x is None:
                if not st['mal'][f]:
                    s_.x, s_.snr, s_.rssi, s_.t = x, st['snr'][f], st['rssi'][f], e[0]
                continue
            age = max(5.0, min(100.0, e[0] - s_.t))
            dr = st['rssi'][f] - s_.rssi
            ctx.append([np.log(age), s_.snr / 10, st['snr'][f] / 10, dr / 3, abs(dr) / 3])
            rel.append(np.stack([s_.x, x, x - s_.x, np.clip(x / (s_.x + RE), 0, RC)]))
            who.append((k, f, x, e[0]))
        if rel:
            out = SESS.run(None, {'rel': np.asarray(rel, np.float32), 'ctx': np.asarray(ctx, np.float32)})[0].ravel()
            nbatch += 1
            for (k, f, x, tt), sc in zip(who, out):
                st = STREAMS[k % len(STREAMS)]; s_ = sta[k]
                r = sc > s_.tau
                s_.rej.append(r)
                if len(s_.rej) == 10:
                    s_.blocks.append(any(s_.rej)); s_.rej = []; s_.blocks = s_.blocks[-10:]; s_.alert = sum(s_.blocks) >= 7
                if not st['mal'][f]:                     # verified (protected) frame: anchor + calibration history
                    s_.hist.append(float(sc)); s_.hist = s_.hist[-500:]; s_.nver += 1
                    if s_.nver % 100 == 0:
                        hh = np.sort(np.asarray(s_.hist)); kk = int(np.ceil((len(hh) + 1) * 0.99))
                        s_.tau = hh[kk - 1] if kk <= len(hh) else np.inf
                    s_.x, s_.snr, s_.rssi, s_.t = x, st['snr'][f], st['rssi'][f], tt
        i = j
    el = time.perf_counter() - t0
    return dict(N=N, frames=int(n), sec=el, us_per_frame=el / n * 1e6, offered_fps=n / (horizon_ms / 1e3),
                cpu_load=el / (horizon_ms / 1e3), batches=nbatch, mean_batch=n / max(nbatch, 1))


if __name__ == '__main__':
    res = []
    for N in [1, 8, 32, 128, 256, 512]:
        r = run(N, horizon_ms=10000.0 if N <= 128 else 4000.0); res.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    state = dict(reference_bytes=51 * 4 + 3 * 4 + 8, history_bytes=500 * 4, alert_bytes=16, counters_bytes=16)
    json.dump(dict(runs=res, state=state), open('/home/claude/work/res/ap_bench_v8.json', 'w'), indent=1)
