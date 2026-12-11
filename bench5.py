import sys, time; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(2)
import torch.nn.functional as Fn
import numpy as np
from dfv2 import dataset as DS, train as T, models as M
tr,va,vs=DS.build_train_val('HY',seed=0)
m=M.build('deltafilm',ctx_mode='both',cdim=5); opt=torch.optim.AdamW(m.parameters(),1e-3)
rng=np.random.default_rng(0)
def step(real):
    idx=rng.permutation(len(tr['y']))[:256]
    if real:
        xr,xp,c,y=T.to_t(tr,idx); rel=T.rel_tensor(xr,xp)
    else:
        rel=torch.rand(256,4,51); c=torch.rand(256,5); y=torch.randint(0,2,(256,)).float()
    l=Fn.binary_cross_entropy_with_logits(m(rel,c),y); opt.zero_grad(); l.backward(); opt.step()
for real in [False, True, False]:
    t=time.time()
    for i in range(20): step(real)
    print('real' if real else 'rand', f'{(time.time()-t)/20*1000:.1f} ms/step')
xr,xp,c,y=T.to_t(tr,np.arange(256)); print(xr.dtype, xr.is_contiguous(), c.dtype, y.dtype, T.rel_tensor(xr,xp).stride())
