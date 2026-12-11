import sys; sys.path.insert(0,'/home/claude/work')
import torch, numpy as np; torch.set_num_threads(1)
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS, train as T, models as M
tr,va,vs=DS.build_train_val('AW',seed=0)
torch.manual_seed(0)
m=M.CNNSiamese(channels=(16,32),embed=32)
xr,xp,c,y=T.to_t(va)
rel=T.rel_tensor(xr,xp)
m.train()
with torch.no_grad():
    for _ in range(20): m.distance(rel[:2000])  # warm BN stats
m.eval()
with torch.no_grad():
    d=m.distance(rel).squeeze(-1).numpy()
print('untrained distance AUC', roc_auc_score(va['y'],d), 'frac zero emb', (m.emb(rel[:,0:1])==0).float().mean().item())
# raw amplitude euclid for reference
print('raw euclid', roc_auc_score(va['y'],((va['xp']-va['xr'])**2).sum(1)))
