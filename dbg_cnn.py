import sys; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(1)
from dfv2 import dataset as DS, train as T
tr,va,vs=DS.build_train_val('AW',seed=0)
for loss,lr,kw in [("bce",1e-3,dict(channels=(16,32),embed=32)),("contrastive",1e-3,dict(channels=(16,32),embed=32))]:
    m,info=T.fit('cnn',kw,tr,va,loss=loss,lr=lr,epochs=6,patience=6,verbose=True)
    print(loss,lr,info['best_val'],flush=True)
