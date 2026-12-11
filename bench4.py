import sys, time; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(1)
if sys.argv[1]=='1': torch.set_flush_denormal(True)
import numpy as np
from dfv2 import dataset as DS, train as T
tr,va,vs=DS.build_train_val('HY',seed=0)
t=time.time()
m,info=T.fit('deltafilm',dict(ctx_mode='both'),tr,va,ctx_cols=[0,1,2,3,4],epochs=2,patience=10,max_steps_per_epoch=120,verbose=True)
print('flush', sys.argv[1], 'total', round(time.time()-t,1))
