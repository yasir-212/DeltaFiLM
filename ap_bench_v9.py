"""v9: end-to-end AP processing cost of the mixed-traffic loop (chain maintenance, q=0.5) on one x86 core.
N stations replay real test streams (cycled over the 28 captures, random start offsets), merged by arrival time.
Per frame: min-max amplitude, station-state lookup, protection flag (Bernoulli q, as in the replay), pair tensor,
ONNX scoring of DeltaFiLM-C (frames within the same 2 ms window are scored as one batch), then
 - protected frame: anchor-to-anchor score -> calibration pool (last 300), recalibration every 50 (conformal quantile
   and fade quantile), fade check, re-anchor (anchor and chain reference);
 - unprotected frame: abstain if the chain reference is older than A_op, else decide; accepted frames extend the chain;
and the gated block-alert update. Output res/ap_bench_v9.json"""
import sys, json, time
import numpy as np
sys.path.insert(0, '/home/claude/work')
import onnxruntime as ort
from dfv2 import data as D, features as F
RE, RC = 0.1, 10.0
Q, A_OP, ALPHA, BETA, N0, EVERY, NPOOL, KB = 0.5, 20.0, 0.01, 0.10, 150, 50, 300, 5
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1; so.log_severity_level = 3
SESS = ort.InferenceSession('/home/claude/work/res/onnx_v7/dfm6c_s0_fp32.onnx', so, providers=['CPUExecutionProvider'])
STREAMS = []
for s, d, _ in D.test_files():
    v = F.PacketView(D.test_capture(s, d))
    STREAMS.append(dict(t=v.t_ms.astype(np.float64), h=np.abs(v.cap.csi).astype(np.float32), snr=v.snr.astype(np.float32),
                        rssi=v.rssi.astype(np.float32), mal=v.cap.is_mal.copy()))


class Station:
    __slots__ = ('ax', 'asnr', 'arssi', 'at', 'cx', 'csnr', 'crssi', 'ct', 'pool', 'nprot', 'tau', 'tauf',
                 'nblk', 'brej', 'bfade', 'blocks', 'alert')

    def __init__(self):
        self.ax = None; self.cx = None; self.pool = []; self.nprot = 0; self.tau = np.inf; self.tauf = np.inf
        self.nblk = 0; self.brej = False; self.bfade = False; self.blocks = []; self.alert = False


def run(N, horizon_ms=20000.0, win_ms=2.0, seed=0):
    rng = np.random.default_rng(seed)
    ev = []
    for k in range(N):
        st = STREAMS[k % len(STREAMS)]; off = rng.uniform(0, max(0.0, st['t'][-1] - st['t'][0] - horizon_ms - 1))
        m = (st['t'] - st['t'][0] >= off) & (st['t'] - st['t'][0] < off + horizon_ms)
        idx = np.where(m)[0]
        ev.append(np.stack([st['t'][idx] - st['t'][0] - off, np.full(len(idx), k), idx], 1))
    ev = np.concatenate(ev); ev = ev[np.argsort(ev[:, 0], kind='stable')]
    prot_draw = rng.random(len(ev)) < Q
    sta = [Station() for _ in range(N)]
    t0 = time.perf_counter(); i = 0; n = len(ev); nbatch = 0; nabst = 0
    while i < n:
        j = i
        while j < n and ev[j, 0] < ev[i, 0] + win_ms:
            j += 1
        rel, ctx, who = [], [], []
        for ii in range(i, j):
            e = ev[ii]; k, f = int(e[1]), int(e[2]); st = STREAMS[k % len(STREAMS)]; s_ = sta[k]
            prot = (not st['mal'][f]) and prot_draw[ii]
            h = st['h'][f]; lo, hi = h.min(), h.max(); x = (h - lo) / (hi - lo + 1e-12)
            if s_.ax is None:
                if prot:
                    s_.ax = s_.cx = x; s_.asnr = s_.csnr = st['snr'][f]; s_.arssi = s_.crssi = st['rssi'][f]; s_.at = s_.ct = e[0]
                continue
            if prot:
                rx, rs, rr, rt = s_.ax, s_.asnr, s_.arssi, s_.at
            else:
                if e[0] - s_.ct > A_OP:
                    nabst += 1; continue                     # PLA abstains: standard 802.11 handling
                rx, rs, rr, rt = s_.cx, s_.csnr, s_.crssi, s_.ct
            age = max(5.0, min(100.0, e[0] - rt)); dr = st['rssi'][f] - rr
            ctx.append([np.log(age), rs / 10, st['snr'][f] / 10, dr / 3, abs(dr) / 3])
            rel.append(np.stack([rx, x, x - rx, np.clip(x / (rx + RE), 0, RC)]))
            who.append((k, f, x, e[0], prot))
        if rel:
            out = SESS.run(None, {'rel': np.asarray(rel, np.float32), 'ctx': np.asarray(ctx, np.float32)})[0].ravel()
            nbatch += 1
            for (k, f, x, tt, prot), sc in zip(who, out):
                st = STREAMS[k % len(STREAMS)]; s_ = sta[k]
                if prot:
                    s_.pool.append(float(sc)); s_.pool = s_.pool[-NPOOL:]; s_.nprot += 1
                    if s_.nprot >= N0 and (s_.nprot - N0) % EVERY == 0:
                        hh = np.sort(np.asarray(s_.pool)); kk = int(np.ceil((len(hh) + 1) * (1 - ALPHA)))
                        s_.tau = hh[kk - 1] if kk <= len(hh) else np.inf
                        s_.tauf = np.quantile(hh, 1 - BETA)
                    if sc > s_.tauf:
                        s_.bfade = True
                    s_.ax = s_.cx = x; s_.asnr = s_.csnr = st['snr'][f]; s_.arssi = s_.crssi = st['rssi'][f]; s_.at = s_.ct = tt
                else:
                    if sc > s_.tau:
                        s_.brej = True
                    else:
                        s_.cx, s_.csnr, s_.crssi, s_.ct = x, st['snr'][f], st['rssi'][f], tt
                s_.nblk += 1
                if s_.nblk == 10:
                    s_.blocks.append(s_.brej and not s_.bfade); s_.blocks = s_.blocks[-10:]
                    s_.alert = sum(s_.blocks) >= KB; s_.nblk = 0; s_.brej = s_.bfade = False
        i = j
    el = time.perf_counter() - t0
    return dict(N=N, frames=int(n), abstained=nabst, sec=el, us_per_frame=el / n * 1e6, offered_fps=n / (horizon_ms / 1e3),
                cpu_load=el / (horizon_ms / 1e3), batches=nbatch, mean_batch=n / max(nbatch, 1))


if __name__ == '__main__':
    res = []
    for N in [1, 8, 32, 128, 256, 512]:
        r = run(N, horizon_ms=10000.0 if N <= 128 else 4000.0); res.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    state = dict(references_bytes=2 * (51 * 4 + 3 * 4 + 8), pool_bytes=NPOOL * 4, alert_bytes=16, counters_bytes=16)
    json.dump(dict(runs=res, state=state), open('/home/claude/work/res/ap_bench_v9.json', 'w'), indent=1)
