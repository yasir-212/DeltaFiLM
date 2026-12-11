# Representation check on TRAINING captures only (S2,S3,S4 contain real Mallory frames).
import sys, numpy as np
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import data as D, pairs as P, features as F
for s, cap in D.train_captures((2,3,4)):
    v=F.PacketView(cap)
    for lo,hi in [(5,15),(5,50),(5,100)]:
        pr=P.gap_matched(cap,gmin=lo,gmax=hi,K=12,seed=0); r,p,y=pr['ref'],pr['prb'],pr['y']
        xr,xp=v.amp[r],v.amp[p]
        a,b=xr-xr.mean(1,keepdims=True),xp-xp.mean(1,keepdims=True)
        pear=1-(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
        eu=((xp-xr)**2).sum(1)
        cc=1-np.abs((v.cs[p]*np.conj(v.cs[r])).mean(1))
        la=np.log(v.amp_raw[p]+1)-np.log(v.amp_raw[r]+1); la=(la-la.mean(1,keepdims=True)).std(1)
        print(f'S{s} age[{lo},{hi}] n={len(y)}  Pearson-amp {roc_auc_score(y,pear):.3f}  Euclid-mm {roc_auc_score(y,eu):.3f}  '
              f'complex-sanitized {roc_auc_score(y,cc):.3f}  logamp-std {roc_auc_score(y,la):.3f}  |dRSSI| {roc_auc_score(y,np.abs(v.rssi[p]-v.rssi[r])):.3f}')
