"""v20 (exploratory, after the pre-registered run): zero-shot external evaluation (Arm A, P_mixed and P_short) of the
hardened DeltaFiLM-C variants, through the frozen ens_score / ens_adaptive / ens_cert_floor of extval/run_extval.py,
the same packs (cache/packs.pkl) and the same per-stream metrics as analyses_v15 (ROC-based detection at exactly 1% FAR).
Per-stream scores are cached under res_ext/zenodo14212401_v20/cache. Output res_ext/zenodo14212401_v20/summary.json.
Usage: python ext_v20.py <m1,m2,...>"""
import hashlib, json, os, pickle, sys
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
W = '/home/claude/work'
sys.path.insert(0, W); sys.path.insert(0, f'{W}/extval')
import run_extval as R  # frozen
SRC = f'{W}/res_ext/zenodo14212401'
OUT = f'{W}/res_ext/zenodo14212401_v20'
os.makedirs(f'{OUT}/cache', exist_ok=True)


def pd_at(y, s, far=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr[fpr <= far]))


def main(names):
    caps, groups, counts, packs = pickle.load(open(f'{SRC}/cache/packs.pkl', 'rb'))
    fn = f'{OUT}/summary.json'
    allr = json.load(open(fn)) if os.path.isfile(fn) else {}
    for m in names:
        obj = [R.load_model(m, s) for s in range(5) if os.path.isfile(os.path.join(R.CK, f'{m}_s{s}.pt'))]
        for proto in ('mixed', 'short'):
            per = {}
            for name, d in sorted(packs[proto].items()):
                h = hashlib.sha1(f'{proto}|{name}'.encode()).hexdigest()[:12]
                f = f'{OUT}/cache/{m}_{h}.npz'
                if os.path.isfile(f):
                    z = np.load(f); s, sa, fl = z['s'], z['sa'], float(z['fl'])
                else:
                    s = R.ens_score(obj, d); sa = R.ens_adaptive(obj, d); fl = R.ens_cert_floor(obj, d)
                    np.savez(f, s=s, sa=sa, fl=fl)
                y = d['y']
                per[name] = dict(auc=float(roc_auc_score(y, s)), auc_c2=float(roc_auc_score(y, sa)), floor=fl,
                                 pd=pd_at(y, s), pd_c2=pd_at(y, sa))
            allr[f'{m}|{proto}'] = dict(per_stream=per, mean={k: float(np.mean([v[k] for v in per.values()]))
                                                               for k in ('auc', 'auc_c2', 'floor', 'pd', 'pd_c2')})
            print(m, proto, {k: round(v, 4) for k, v in allr[f'{m}|{proto}']['mean'].items()}, flush=True)
            json.dump(allr, open(fn, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1].split(','))
