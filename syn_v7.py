"""v7 synthetic replication with a second receiver and an END-TO-END adaptive power attack.

Detectors are trained exactly as in run_final.py (regime HY, same hyper-parameters, validation-only checkpoint
selection) on the synthetic receiver-A training captures (dfv2/synth.py, frozen before any detector was trained),
and evaluated once on synthetic test captures (4 environments x 7 separations) seen through receiver A and, without
retraining, through receiver B (different bit depth, AGC target, I/Q imbalance and filter response).
Attack 'e2e': for every impostor probe the attacker picks, from the same 64 legitimate power-evidence vectors plus the
19-point grid as C2*, the received-power change that minimises its EXPECTED detector score (mean over 4 noise draws;
the attacker knows the detector and its own noise-free channel but cannot choose the receiver's noise); the probe is then
RE-GENERATED from its noise-free channel at the shifted SNR with a fresh noise draw (receiver noise, AGC, I/Q,
quantization), so raising the power also removes estimation noise and lowering it adds noise -- the full physical
effect of a transmit-power change. 'e2e_oracle' (stress test): the attacker keeps the best single noise draw.
Usage: python syn_v7.py train m1,m2 0-2 | eval m1,m2 | report m1,m2"""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, '/home/claude/work')
torch.set_num_threads(int(os.environ.get("NTH", "2")))
from dfv2 import synth as S, data as D, dataset as DS, train as T, models as M, metrics as Mx, features as F

CFG = json.load(open('/home/claude/work/final_config.json'))
ROOT = '/home/claude/work/res/syn'
CK, SCO = f'{ROOT}/ckpt', f'{ROOT}/scores'
for p in (CK, SCO):
    os.makedirs(p, exist_ok=True)
D.train_captures = lambda scenarios=(1, 2, 3, 4): S.train_captures(scenarios, 'A')
BLIND = {'cnn', 'dfm3_csi'}
K_POOL, GRID = 64, np.arange(-9, 10, 1.0)
ALPHAS = [0.01, 0.02, 0.05, 0.1]
NR = 4


def use_rx(rx):
    D.test_capture = lambda s, d: S.test_capture(s, d, rx)


def train(methods, seeds):
    tr, va, vs = DS.build_train_val('HY', seed=0)
    print('syn train pairs', len(tr['y']), 'val', len(vs['y']), flush=True)
    for m in methods:
        spec = CFG['methods'][m]
        for seed in seeds:
            tag = f'{m}_s{seed}'
            if os.path.isfile(f'{CK}/{tag}.pt'):
                continue
            t0 = time.time()
            model, info = T.fit(spec['arch'], spec.get('kw', {}), tr, vs, ctx_cols=spec.get('ctx'), seed=seed,
                                lr=spec.get('lr', 1e-3), loss=spec.get('loss', 'bce'), noise=spec.get('noise', 0.0),
                                epochs=spec.get('epochs', 40), patience=spec.get('patience', 6),
                                max_steps_per_epoch=spec.get('max_steps'), forge_p=spec.get('forge_p', 0.0),
                                robust_select=spec.get('robust', False), forge_worst=spec.get('worst', 0),
                                aux_csi=spec.get('aux', 0.0))
            torch.save(model.state_dict(), f'{CK}/{tag}.pt')
            json.dump({'best_val': info['best_val'], 'epochs': info['epochs'], 'sec': time.time() - t0},
                      open(f'{CK}/{tag}.json', 'w'))
            print(tag, 'val', round(info['best_val'], 4), 'ep', info['epochs'], f'{time.time() - t0:.0f}s', flush=True)


def load(m):
    spec = CFG['methods'][m]; out = []
    for s in range(10):
        f = f'{CK}/{m}_s{s}.pt'
        if not os.path.isfile(f):
            continue
        kw = dict(spec.get('kw', {}))
        if spec['arch'] in ('deltafilm', 'mlp', 'certfilm', 'certmlp') and spec.get('ctx') is not None:
            kw['cdim'] = len(spec['ctx'])
        model = M.build(spec['arch'], **kw); model.load_state_dict(torch.load(f)); model.eval()
        out.append((model, spec.get('ctx')))
    return out


def score(models, d):
    return np.mean([T.predict(m, d, c) for m, c in models], 0)


def e2e_rows(d, v, rx, rng, pick=None):
    att = np.where(d['y'] == 1)[0]
    leg = np.where(d['y'] == 0)[0]
    pick = leg if len(leg) <= K_POOL else leg[rng.choice(len(leg), K_POOL, replace=False)]
    targets = np.concatenate([d['ctx'][pick, 3] * 3.0, GRID])          # target received-power change (dB)
    nc = len(targets)
    big = {k: np.repeat(val[att], nc, 0) for k, val in d.items()}
    tgt = np.tile(targets, len(att))
    nat = np.repeat(d['ctx'][att, 3] * 3.0, nc)
    delta = tgt - nat                                                    # physical transmit-power change (dB)
    p = np.repeat(d['prb'][att], nc)
    cap = v.cap
    snr_new = np.clip(cap.fields['snr_true'][p].astype(np.float64) + delta, 0.0, 60.0)
    big['_snr'] = snr_new; big['_p'] = p
    csi = S.estimate(cap.fields['h_clean'][p], snr_new, rx, rng)
    big['xp'] = F.minmax(np.abs(csi))
    big['ctx'][:, 2] = big['ctx'][:, 1] + tgt / 10.0                     # receiver noise floor is fixed
    big['ctx'][:, 3] = tgt / 3.0
    big['ctx'][:, 4] = np.abs(tgt) / 3.0
    return att, nc, big


def evaluate(m):
    models = load(m)
    cert = hasattr(models[0][0], 'parts')
    for rx in ('A', 'B'):
        fout = f'{SCO}/{m}_{rx}.npz'
        if os.path.isfile(fout):
            continue
        use_rx(rx); store = {}
        for s, dc, _ in D.test_files():
            for proto in ('short', 'mixed'):
                d, v = DS.build_test_file(s, dc, proto, seed=0)
                clean = score(models, d)
                store[f'{proto}|{s}_{dc}|y'] = d['y']; store[f'{proto}|{s}_{dc}|clean'] = clean
                if cert:
                    store[f'{proto}|{s}_{dc}|sc'] = np.mean([T.cert_parts(mm, d, c)[0] for mm, c in models], 0)
                if proto != 'short':
                    continue
                rng = np.random.default_rng(7000 + 1000 * s + dc)
                att, nc, big = e2e_rows(d, v, rx, rng)
                snr_new, p = big.pop('_snr'), big.pop('_p')
                hc = v.cap.fields['h_clean']
                s1 = score(models, big); acc = s1.copy()
                for _ in range(NR - 1):
                    big['xp'] = F.minmax(np.abs(S.estimate(hc[p], snr_new, rx, rng))); acc += score(models, big)
                orc = clean.copy(); orc[att] = s1.reshape(len(att), nc).min(1)
                k = (acc / NR).reshape(len(att), nc).argmin(1); pick = np.arange(len(att)) * nc + k
                sub = {kk: vv[pick] for kk, vv in big.items()}
                sub['xp'] = F.minmax(np.abs(S.estimate(hc[p[pick]], snr_new[pick], rx, rng)))   # fresh draw
                e2e = clean.copy(); e2e[att] = score(models, sub)
                store[f'{proto}|{s}_{dc}|e2e'] = e2e; store[f'{proto}|{s}_{dc}|e2e_oracle'] = orc
                store[f'{proto}|{s}_{dc}|delta'] = (snr_new[pick] - v.cap.fields['snr_true'][p[pick]]).astype(np.float32)
                if cert:
                    store[f'{proto}|{s}_{dc}|sc_att'] = np.mean([T.cert_parts(mm, sub, c)[0] for mm, c in models], 0)
        np.savez_compressed(fout, **store)
        print('eval', m, rx, flush=True)


def summarize(m, rx):
    z = np.load(f'{SCO}/{m}_{rx}.npz')
    out = {}
    for proto in ('short', 'mixed'):
        files = sorted({k.split('|')[1] for k in z.files if k.startswith(proto + '|')})
        g = lambda key: [z[f'{proto}|{f}|{key}'] for f in files]
        ys, cl = g('y'), g('clean')
        r = {'auc': float(np.mean([Mx.auc(y, c) for y, c in zip(ys, cl)]))}
        y = np.concatenate(ys); c = np.concatenate(cl); L = c[y == 0]
        thr = [np.quantile(L, 1 - a) for a in ALPHAS]
        r['pd'] = [float((c[y == 1] > t).mean()) for t in thr]
        if f'{proto}|{files[0]}|sc' in z.files:
            sc = g('sc'); r['auc_sc'] = float(np.mean([Mx.auc(yy, s_) for yy, s_ in zip(ys, sc)]))
            scc = np.concatenate(sc); r['floor'] = [float((scc[y == 1] > t).mean()) for t in thr]
        if proto == 'short':
            e = g('e2e'); r['auc_e2e'] = float(np.mean([Mx.auc(yy, ee) for yy, ee in zip(ys, e)]))
            ee = np.concatenate(e); r['pd_e2e'] = [float((ee[y == 1] > t).mean()) for t in thr]
            o = g('e2e_oracle'); r['auc_e2e_oracle'] = float(np.mean([Mx.auc(yy, oo) for yy, oo in zip(ys, o)]))
            oo = np.concatenate(o); r['pd_e2e_oracle'] = [float((oo[y == 1] > t).mean()) for t in thr]
            dl = np.concatenate(g('delta')); r['delta_mean'] = float(dl.mean()); r['delta_frac_neg'] = float((dl < 0).mean())
            if 'floor' in r:
                sa = np.concatenate(g('sc_att'))
                r['frac_sc_lowered'] = float((sa < scc[y == 1] - 1e-6).mean())
                r['floor_e2e'] = [float((sa > t).mean()) for t in thr]
        out[proto] = r
    return out


if __name__ == '__main__':
    cmd, ms = sys.argv[1], sys.argv[2].split(',')
    if cmd == 'train':
        a, b = sys.argv[3].split('-'); train(ms, list(range(int(a), int(b) + 1)))
    elif cmd == 'eval':
        for m in ms:
            evaluate(m)
    elif cmd == 'noisefloor':
        pass
    else:
        res = {m: {rx: summarize(m, rx) for rx in ('A', 'B')} for m in ms}
        json.dump(dict(alphas=ALPHAS, res=res), open(f'{ROOT}/report.json', 'w'), indent=1)
        for m in ms:
            for rx in ('A', 'B'):
                r = res[m][rx]
                print(f"{m:12s} {rx} short auc {r['short']['auc']:.4f} e2e {r['short']['auc_e2e']:.4f} "
                      f"pd1 {r['short']['pd'][0]:.3f}->{r['short']['pd_e2e'][0]:.3f} | mixed auc {r['mixed']['auc']:.4f}"
                      + (f" | sc {r['short']['auc_sc']:.4f} floor1 {r['short']['floor'][0]:.3f} e2e-floor1 {r['short']['floor_e2e'][0]:.3f} low {r['short']['frac_sc_lowered']:.3f}" if 'floor' in r['short'] else ''))


def noisefloor(m, rx, NRf=16, Dgrid=np.arange(-15, 10, 1.0)):
    """Noise-aware certified floor (Corollary cor:noise) on the synthetic test captures, both directions of power
    control: each impostor probe is re-generated from its noise-free channel at SNR + D for D in [-15, +9] dB."""
    models = load(m); use_rx(rx)
    z = np.load(f'{SCO}/{m}_{rx}.npz')
    files = sorted({k.split('|')[1] for k in z.files if k.startswith('short|')})
    y = np.concatenate([z[f'short|{f}|y'] for f in files]); Sc = np.concatenate([z[f'short|{f}|clean'] for f in files])
    thr = np.array([np.quantile(Sc[y == 0], 1 - a) for a in ALPHAS])
    mins, curve, n_all = [], np.zeros((len(Dgrid), len(ALPHAS))), 0
    for s, dc, _ in D.test_files():
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(51000 + 1000 * s + dc)
        att = np.where(d['y'] == 1)[0]; imp = {k: val[att] for k, val in d.items()}
        p = d['prb'][att]; hc = v.cap.fields['h_clean'][p]; snr0 = v.cap.fields['snr_true'][p].astype(np.float64)
        P = np.zeros((len(Dgrid), len(att), len(ALPHAS)))
        for i, Dv in enumerate(Dgrid):
            snr = np.clip(snr0 + Dv, 0.0, 60.0)
            for _ in range(NRf):
                imp['xp'] = F.minmax(np.abs(S.estimate(hc, snr, rx, rng)))
                sc = np.mean([T.cert_parts(mm, imp, c)[0] for mm, c in models], 0)
                P[i] += (sc[:, None] > thr[None, :])
            P[i] /= NRf
        mins.append(P.min(0)); curve += P.sum(1); n_all += len(att)
    mins = np.concatenate(mins)
    out = dict(alphas=ALPHAS, noise_floor=mins.mean(0).tolist(), fixed_offset_floor=(curve / n_all).min(0).tolist(),
               floor_vs_D={str(int(Dv)): (curve[i] / n_all).tolist() for i, Dv in enumerate(Dgrid)}, R=NRf)
    f = f'{ROOT}/noisefloor.json'; res = json.load(open(f)) if os.path.isfile(f) else {}
    res[f'{m}_{rx}'] = out; json.dump(res, open(f, 'w'), indent=1)
    print(m, rx, {k: np.round(v, 4).tolist() for k, v in out.items() if k in ('noise_floor', 'fixed_offset_floor')}, flush=True)


if __name__ == '__main__' and sys.argv[1] == 'noisefloor':
    for m in sys.argv[2].split(','):
        for rx in ('A', 'B'):
            noisefloor(m, rx)
