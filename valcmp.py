import sys, glob, os, numpy as np
sys.path.insert(0,'/home/claude/work')
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS
reg=sys.argv[1]
tr,va,vs=DS.build_train_val(reg,seed=0)
def pf(s, d=va, short=False):
    a=[]
    for f in np.unique(d['file']):
        m=d['file']==f
        if short: m&=d['age']<15
        if 0<d['y'][m].sum()<m.sum(): a.append(roc_auc_score(d['y'][m],s[m]))
    return np.mean(a)
rows={}
for fn in sorted(glob.glob(f'res/scores/{reg}/*.npz')):
    name=os.path.basename(fn)[:-4].rsplit('_s',1)[0]
    z=np.load(fn); rows.setdefault(name,[]).append((pf(z['val_real']),pf(z['val_real'],short=True),roc_auc_score(va['y'],z['val_real'])))
for k,v in sorted(rows.items(), key=lambda kv:-np.mean([x[0] for x in kv[1]])):
    v=np.array(v); print(f'{k:14s} n={len(v)} val_mixed(per-file)={v[:,0].mean():.4f}±{v[:,0].std():.4f} val_short={v[:,1].mean():.4f} pooled={v[:,2].mean():.4f}')
