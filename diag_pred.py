# Validation-only check (training captures S2-S4): does a predicted reference from the trusted Bob history help?
import sys, numpy as np
sys.path.insert(0, '/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import data as D, pairs as P, features as F
def prev_bobs(cap, ref, M):
    bob=np.where(~cap.is_mal)[0]; pos=np.searchsorted(bob, ref)
    out=np.stack([bob[np.clip(pos-m,0,None)] for m in range(M)],1)  # ref, previous bob, ...
    return out
for s, cap in D.train_captures((2,3,4)):
    v=F.PacketView(cap); t=v.t_ms; A=v.amp
    for lo,hi in [(5,15),(5,100)]:
        pr=P.gap_matched(cap,lo,hi,12,seed=0); r,p,y=pr['ref'],pr['prb'],pr['y']
        H=prev_bobs(cap,r,4)
        a1=t[p]-t[H[:,0]]; d12=np.maximum(t[H[:,0]]-t[H[:,1]],1.0)
        e=lambda ref: ((A[p]-ref)**2).sum(1)
        single=e(A[H[:,0]])
        mean2=e(F.minmax(A[H[:,:2]].mean(1))); mean4=e(F.minmax(A[H].mean(1)))
        for lam in [0.25,0.5,1.0]:
            ext=A[H[:,0]]+lam*(A[H[:,0]]-A[H[:,1]])*np.minimum(a1/d12,3)[:,None]
            if lam==0.5: ext05=e(np.clip(ext,0,1))
            if lam==1.0: ext10=e(np.clip(ext,0,1))
        # min distance over the trusted history
        mind=np.min(np.stack([e(A[H[:,m]]) for m in range(4)],1),1)
        print(f'S{s} [{lo},{hi}] single {roc_auc_score(y,single):.3f} mean2 {roc_auc_score(y,mean2):.3f} mean4 {roc_auc_score(y,mean4):.3f} '
              f'extrap.5 {roc_auc_score(y,ext05):.3f} extrap1 {roc_auc_score(y,ext10):.3f} min-over-history {roc_auc_score(y,mind):.3f}')
