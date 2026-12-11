import sys, csv, os; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(2)
import numpy as np
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, train as T
tr,va,vs=DS.build_train_val('HY',seed=0)
def pf(s,short=False):
    a=[]
    for f in np.unique(va['file']):
        m=va['file']==f
        if short: m&=va['age']<15
        a.append(roc_auc_score(va['y'][m],s[m]))
    return np.mean(a)
for spec in sys.argv[1:]:
    parts=spec.split(':'); mode,cols,seed=parts[:3]; cols=[int(c) for c in cols.split(',')]; seed=int(seed)
    ex=dict(kv.split('=') for kv in parts[3].split(';')) if len(parts)>3 else {}
    kw=dict(ctx_mode=mode)
    if 'filters' in ex: kw['filters']=tuple(int(x) for x in ex['filters'].split('-'))
    if 'emb' in ex: kw['emb']=int(ex['emb'])
    if 'dropout' in ex: kw['dropout']=float(ex['dropout'])
    m,info=T.fit('deltafilm',kw,tr,va,ctx_cols=cols,seed=seed,epochs=int(ex.get('epochs',40)),patience=int(ex.get('patience',6)),
                 max_steps_per_epoch=int(ex.get('steps',120)),noise=float(ex.get('noise',0)),lr=float(ex.get('lr',1e-3)))
    s=T.predict(m,va,cols)
    line=[spec, round(pf(s),4), round(pf(s,True),4), info['epochs'], info['params']]
    print(*line, flush=True)
    with open('res/val_v21.csv','a') as fh: csv.writer(fh).writerow(line)
