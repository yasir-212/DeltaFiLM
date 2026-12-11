import sys, time, numpy as np
sys.path.insert(0,'/home/claude/work')
from dfv2 import dataset as DS, train as T
for reg in ['AW','AG']:
    t=time.time(); tr,var,vas=DS.build_train_val(reg, seed=0)
    print(reg,'train',len(tr['y']),'pos',int((tr['y']==0).sum()),'neg',int(tr['y'].sum()),'| val-real',len(var['y']),int(var['y'].sum()),'| val-sur',len(vas['y']), f'{time.time()-t:.1f}s')
    print('  per-scen train counts', {int(s):int((tr['scen']==s).sum()) for s in np.unique(tr['scen'])})
tr,var,vas=DS.build_train_val('AW', seed=0)
m,info=T.fit('deltafilm',{},tr,var,epochs=3,verbose=True)
print(info['params'], info['best_val'])
