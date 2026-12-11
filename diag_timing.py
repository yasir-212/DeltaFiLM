import sys, glob, numpy as np
sys.path.insert(0,'/home/claude/work')
from dfv2 import dataset as DS, data as D, metrics as Mx
T={f'{s}_{d}': DS.build_test_file(s,d,'short',seed=0)[0] for s,d,_ in D.test_files()}
_,va,vs=DS.build_train_val('HY',seed=0)
cm=(vs['y']==0)&(vs['age']<15)
bins=[(5,7),(7,9),(9,11),(11,13),(13,15)]
for m in ['dfm','dfm_csi','mlp_ctx','gbdt_ctx','cnn','pearson']:
    zs=[dict(np.load(f)) for f in sorted(glob.glob(f'res/scores/HY/{m}_s[0-9]*.npz'))]
    z={k:np.mean([q[k] for q in zs],0) for k in zs[0]}
    thr=Mx.threshold_for_far(z['val_sur'][cm],0.05)
    out=[]
    for lo,hi in bins:
        a=[];P=[]
        for k,d in T.items():
            s=z[f'short|{k}']; keep=(d['y']==0)|((d['age']>=lo)&(d['age']<hi))
            if d['y'][keep].sum()>5: a.append(Mx.auc(d['y'][keep],s[keep])); P.append(s[(d['y']==1)&keep])
        out.append(f'[{lo},{hi}) auc={np.mean(a):.3f} pd5={(np.concatenate(P)>thr).mean():.3f}')
    print(m,' | '.join(out))
