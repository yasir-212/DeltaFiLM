import sys, numpy as np
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import data as D, pairs as P
print('duplicates among used files:', D.verify_no_train_test_duplicates())
def mm(a):
    lo=a.min(1,keepdims=True); hi=a.max(1,keepdims=True); return (a-lo)/(hi-lo+1e-8)
def pearson_dist(A,B):
    A=A-A.mean(1,keepdims=True); B=B-B.mean(1,keepdims=True)
    return 1-(A*B).sum(1)/np.sqrt((A*A).sum(1)*(B*B).sum(1)+1e-12)
rows=[]
for s,d,f in D.test_files():
    c=D.test_capture(s,d); amp=mm(c.amp)
    out=[f'S{s}-{d:2d}cm', len(c), int(c.is_mal.sum())]
    for name,pr in [('legacy',P.legacy_consecutive(c)),('matched',P.gap_matched(c,seed=0))]:
        y=pr['y']; r,p=pr['ref'],pr['prb']
        a_gap=roc_auc_score(y,-pr['gap_ms'])            # small gap -> attack
        a_rssi=roc_auc_score(y,np.abs(c.rssi[p]-c.rssi[r]))
        a_mcs=roc_auc_score(y,np.abs(c.fields['mcs'][p]-c.fields['mcs'][r]))
        a_len=roc_auc_score(y,np.abs(c.fields['sig_len'][p]-c.fields['sig_len'][r]))
        a_pc=roc_auc_score(y,pearson_dist(amp[r],amp[p]))
        out += [name, len(y), int(y.sum()), round(a_gap,3), round(a_rssi,3), round(a_mcs,3), round(a_len,3), round(a_pc,3)]
    rows.append(out); print(*out)
R=np.array([[r[6],r[7],r[8],r[9],r[10],r[14],r[15],r[16],r[17],r[18]] for r in rows],float)
print('MEAN legacy  gapAUC %.3f  dRSSI %.3f  dMCS %.3f  dLen %.3f  Pearson %.3f'%tuple(R[:,:5].mean(0)))
print('MEAN matched gapAUC %.3f  dRSSI %.3f  dMCS %.3f  dLen %.3f  Pearson %.3f'%tuple(R[:,5:].mean(0)))
