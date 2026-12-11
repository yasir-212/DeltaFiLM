import sys, numpy as np; sys.path.insert(0,'/home/claude/work')
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from dfv2 import dataset as DS
tr,va,vs=DS.build_train_val('HY',seed=0)
names=['pearson','cplx_coh','mean|d|','mean d2','max|d|','std d','tv d','logratio std','logratio max','log_age','snr_ref','snr_probe']+[f'band{i}' for i in range(8)]+['drssi']
def pf(s,short=False):
    a=[]
    for f in np.unique(va['file']):
        m=va['file']==f
        if short: m&=va['age']<15
        a.append(roc_auc_score(va['y'][m],s[m]))
    return np.mean(a)
for tag,cols in [('ctx-only(age,snr_r,snr_p,drssi)',[9,10,11,20]),('drssi only',[20]),('snr_p only',[11]),('csi+drssi (no abs snr)',[i for i in range(21) if i not in (10,11)]),('all',list(range(21)))]:
    clf=lgb.LGBMClassifier(n_estimators=2000,learning_rate=0.03,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=0,n_jobs=1,verbose=-1)
    clf.fit(tr['hc'][:,cols],tr['y'],eval_set=[(va['hc'][:,cols],va['y'])],eval_metric='auc',callbacks=[lgb.early_stopping(100,verbose=False)])
    s=clf.predict_proba(va['hc'][:,cols])[:,1]
    print(f'{tag:34s} mixed {pf(s):.4f} short {pf(s,True):.4f}')
    if tag=='all':
        imp=clf.booster_.feature_importance('gain'); o=np.argsort(-imp)[:8]
        print('  top gain:',[(names[i],round(imp[i]/imp.sum(),3)) for i in o])
# raw drssi stats per class
print('val |drssi| legit/attack mean', np.abs(va['hc'][va['y']==0,20]).mean(), np.abs(va['hc'][va['y']==1,20]).mean())
print('val snr_probe legit/attack mean', va['hc'][va['y']==0,11].mean(), va['hc'][va['y']==1,11].mean())
