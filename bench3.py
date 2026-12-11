import sys, time; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(1)
import numpy as np
from dfv2 import dataset as DS, train as T
t=time.time(); tr,va,vs=DS.build_train_val('HY',seed=0); print('build',time.time()-t)
t=time.time(); idx=np.random.permutation(len(tr['y']))[:256]
for i in range(50): xr,xp,c,y=T.to_t(tr,idx)
print('to_t x50', time.time()-t)
m,info=T.fit('deltafilm',{},tr,va,ctx_cols=[0,1,2],epochs=2,patience=6,max_steps_per_epoch=120,verbose=True)
