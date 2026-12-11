"""v14: signal-level attack for FCN-Siamese, identical to sigattack_v7.compute_phys (same seeds, same RNG order per file)
but cached per test file so that it can resume after a restart. Usage: python run_sig_fcn_v14.py"""
import os, sys
import numpy as np
sys.path.insert(0, '/home/claude/work')
import run_baselines_v14  # noqa: F401  (patches run_sec_v4.Neural)
import sigattack_v7 as SA
from dfv2 import dataset as DS, data as D

PART = f'{SA.OUT}/parts_fcn'; os.makedirs(PART, exist_ok=True)


def main(name='fcn', NR=4, shard=0, nshard=1):
    obj = SA.R.Neural(name)
    for s, dc, _ in D.test_files()[shard::nshard]:
        f = f'{PART}/{s}_{dc}.npz'
        if os.path.isfile(f):
            continue
        d, v = DS.build_test_file(s, dc, 'short', seed=0)
        rng = np.random.default_rng(9000 + 1000 * s + dc)
        clean = obj.score(d, v)
        att, nc, big, delta, p = SA.attack_rows(d, v, rng)
        snr = v.snr[p].astype(np.float64)
        acc = obj.score(big, v)
        for _ in range(NR - 1):
            big['xp'] = SA.noisy_amp(v.cap.csi[p], snr, delta, rng); acc = acc + obj.score(big, v)
        k = (acc / NR).reshape(len(att), nc).argmin(1)
        pick = np.arange(len(att)) * nc + k
        sub = {kk: vv[pick] for kk, vv in big.items()}
        sub['xp'] = SA.noisy_amp(v.cap.csi[p[pick]], snr[pick], delta[pick], rng)
        phys = clean.copy(); phys[att] = obj.score(sub, v)
        np.savez_compressed(f, y=d['y'], clean=clean, phys=phys, delta=delta[pick])
        print('phys', name, s, dc, flush=True)
    if any(not os.path.isfile(f'{PART}/{s}_{dc}.npz') for s, dc, _ in D.test_files()):
        print('shard done', shard); return
    store = {}
    for s, dc, _ in D.test_files():
        z = np.load(f'{PART}/{s}_{dc}.npz')
        for k in ('y', 'clean', 'phys', 'delta'):
            store[f'{s}_{dc}|{k}'] = z[k]
    np.savez_compressed(f'{SA.OUT}/{name}_phys.npz', **store)
    print('done', name)


if __name__ == '__main__':
    main(shard=int(sys.argv[1]) if len(sys.argv) > 1 else 0, nshard=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
