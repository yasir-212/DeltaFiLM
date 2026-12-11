import sys, numpy as np; sys.path.insert(0,'/home/claude/work')
from dfv2 import data as D, features as F, closedloop as CL, classical as C, dataset as DS, metrics as Mx
_,va,vs=DS.build_train_val('HY',seed=0); m=(vs['y']==0)&(vs['age']<15)
legit=C.pearson({k:v[m] for k,v in vs.items()})
sc=CL.Scorer(kind='pearson'); v=F.PacketView(D.test_capture(2,12))
for far in [0.01,0.05]:
    tau=Mx.threshold_for_far(legit,far); tu=float(np.quantile(legit,0.5))
    print(far, 'tau',round(tau,4),'tau_upd',round(tu,4))
    for pol in ['oracle','naive','guarded']:
        print('  ',pol, {k:(round(x,3) if isinstance(x,float) else x) for k,x in CL.simulate(v,sc,tau,tu,pol).items()})
