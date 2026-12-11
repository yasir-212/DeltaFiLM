import sys, numpy as np
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import data as D, pairs as P
def mm(a):
    lo=a.min(1,keepdims=True); hi=a.max(1,keepdims=True); return (a-lo)/(hi-lo+1e-8)
def pearson_dist(A,B):
    A=A-A.mean(1,keepdims=True); B=B-B.mean(1,keepdims=True)
    return 1-(A*B).sum(1)/np.sqrt((A*A).sum(1)*(B*B).sum(1)+1e-12)
edges=[5,15,25,35,50,75,100,200,400]
res={e:[] for e in edges[:-1]}; resr={e:[] for e in edges[:-1]}; nn={e:[] for e in edges[:-1]}
for s,d,f in D.test_files():
    c=D.test_capture(s,d); amp=mm(c.amp)
    pr=P.gap_matched(c,gmin=5,gmax=400,K=40,seed=0)
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(pr['gap_ms']>=lo)&(pr['gap_ms']<hi); y=pr['y'][m]
        if y.sum()<20 or (1-y).sum()<20: continue
        r,p=pr['ref'][m],pr['prb'][m]
        res[lo].append(roc_auc_score(y,pearson_dist(amp[r],amp[p])))
        resr[lo].append(roc_auc_score(y,np.abs(c.rssi[p]-c.rssi[r])))
        nn[lo].append(len(y))
for lo,hi in zip(edges[:-1],edges[1:]):
    print(f'age [{lo:3d},{hi:3d}) ms  files={len(res[lo]):2d}  pairs/file={np.mean(nn[lo]):6.0f}  Pearson AUC={np.mean(res[lo]):.3f}  |dRSSI| AUC={np.mean(resr[lo]):.3f}')
