#!/bin/bash
# v20 evaluation queue for DeltaFiLM-C+ (dfm7c_cap) and the live-impairment experiment
cd /home/claude/work
export NTH=2
python3 floor_v5.py compute dfm7c_cap > logs/v20_floor.log 2>&1
python3 floor_v5.py report dfm6c,dfm7c_cap >> logs/v20_floor.log 2>&1
python3 -c "
import json,sys; sys.path.insert(0,'/home/claude/work')
import eqfar_loco_v8 as E
r={n:E.run(n) for n in ['dfm6c','dfm7c_cap']}
json.dump(r,open('/home/claude/work/res/security/eqfar/loco_v20.json','w'),indent=1)
for n,v in r.items(): print(n,[{k:round(x,4) for k,x in p.items()} for p in v['pooled']])
" > logs/v20_loco.log 2>&1
python3 ext_v20.py dfm7c_cap > logs/v20_ext.log 2>&1
python3 cert_ibp_v9.py dfm7c_cap timing > logs/v20_ibp_timing.log 2>&1
python3 csi_emul_v20.py dfm7c_cap,dfm6c > logs/v20_emul.log 2>&1
python3 impair_v20.py live pearson,litenp,litenp_tuned,cnn,cnn_tuned,fcn,fcn_tuned,mlp_ctx,dfm5,dfm2i,dfm6c,dfm7c_cap > logs/v20_impair.log 2>&1
NR=32 python3 noisefloor_v8.py dfm7c_cap > logs/v20_noisefloor.log 2>&1
NR=32 python3 cert_ibp_v9.py dfm7c_cap joint > logs/v20_ibp_joint.log 2>&1
echo DONE > logs/v20_queue.done
