import sys, time, cProfile, pstats; sys.path.insert(0,'/home/claude/work')
import torch; torch.set_num_threads(2)
from dfv2 import dataset as DS, train as T
tr,va,vs=DS.build_train_val('HY',seed=0)
cProfile.run("T.fit('deltafilm',dict(ctx_mode='both'),tr,va,ctx_cols=[0,1,2,3,4],epochs=1,patience=10,max_steps_per_epoch=120)", '/tmp/prof')
pstats.Stats('/tmp/prof').sort_stats('cumtime').print_stats(14)
