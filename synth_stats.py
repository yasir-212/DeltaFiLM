import sys; sys.path.insert(0,'.')
import numpy as np
from dfv2 import synth as S
rx=sys.argv[1] if len(sys.argv)>1 else 'A'
def nz(Z):
    X=np.abs(Z).astype(float); return (X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+1e-9)
def ac(Z,lag): X=nz(Z); return (X[lag:]*X[:-lag]).mean(1).mean()
for s in [1,2,3,4]:
    c=S.test_capture(s,12,rx); b=np.where(~c.is_mal)[0]; a=np.abs(c.csi[b]).astype(float)
    print('env',s,'cv %.3f'%(a.std(1)/a.mean(1)).mean(),'snr %.1f'%c.fields['snr_true'][b].mean(),'rssi sd %.1f'%c.rssi[b].std(),' '.join('L%d:%.2f'%(l,ac(c.csi[b],l)) for l in [1,3,5,8,20]))
for dcm in [3,6,12,36]:
    vals=[]
    for s in [1,2,3,4]:
        cc=S.test_capture(s,dcm,rx); bb=np.where(~cc.is_mal)[0]; mm=np.where(cc.is_mal)[0]; mm=mm[mm>bb[0]]
        xb=nz(cc.csi); prev=bb[np.searchsorted(bb,mm)-1]; vals.append((xb[prev]*xb[mm]).mean(1).mean())
    print('d',dcm,'Bob(prev)-Mal corr',np.round(vals,3))
