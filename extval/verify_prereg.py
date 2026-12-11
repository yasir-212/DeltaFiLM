"""Verify the pre-registration record of the external validation (extval/PREREG_SHA256.txt, frozen 2026-12-03 23:11 UTC).
Run from the package root:  python extval/verify_prereg.py
Checks
  1-3  SHA-256 of PROTOCOL.md, load_multitx.py and run_extval.py;
  4    the configuration frozen at pre-registration. final_config.json later gained entries for detectors added after
       the external run (tuned published detectors, DeltaFiLM-M, development round 6). The frozen file is kept as
       res/final_config_v18_before_v19.json. The script checks its hash and that every pre-registered entry is
       identical in the current final_config.json;
  5    the 35 pre-registered checkpoints: SHA-256 over the concatenated binary SHA-256 digests of
       res/ckpt/HY/{cnn,dfm3_csi,mlp_ctx,mlp_ctx_aca,dfm5,dfm2i,dfm6c}_s0..s4.pt, in file-name order."""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rec = [l.split(None, 1) for l in open(os.path.join(ROOT, 'extval', 'PREREG_SHA256.txt')) if l.strip() and not l.startswith('#')]
H = {name.strip().split()[0]: h for h, name in rec}
ok = True


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), 'rb').read()).hexdigest()


for f in ('PROTOCOL.md', 'load_multitx.py', 'run_extval.py'):
    good = sha(f'extval/{f}') == H[f]; ok &= good
    print(f'{f:28s} {"OK" if good else "MISMATCH"}')
frozen = 'res/final_config_v18_before_v19.json'
good = sha(frozen) == H['../final_config.json']; ok &= good
ms = ['cnn', 'dfm3_csi', 'mlp_ctx', 'mlp_ctx_aca', 'dfm5', 'dfm2i', 'dfm6c']
a = json.load(open(os.path.join(ROOT, frozen))); b = json.load(open(os.path.join(ROOT, 'final_config.json')))
A, B = a.get('methods', a), b.get('methods', b)
same = all(A[m] == B[m] for m in ms); ok &= same
print(f'{"frozen final_config":28s} {"OK" if good else "MISMATCH"}; pre-registered entries unchanged now: {same}')
names = sorted(f'{m}_s{s}.pt' for m in ms for s in range(5))
agg = hashlib.sha256(b''.join(hashlib.sha256(open(os.path.join(ROOT, 'res/ckpt/HY', n), 'rb').read()).digest() for n in names)).hexdigest()
good = agg == [h for h, n in rec if 'ckpt' in n][0]; ok &= good
print(f'{"35 checkpoints":28s} {"OK" if good else "MISMATCH"}')
print('ALL OK' if ok else 'VERIFICATION FAILED')
sys.exit(0 if ok else 1)
