#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while ! grep -q V4_TRAIN_DONE logs/queue_v4.log; do sleep 15; done
python3 run_sec_v4.py > logs/v4_attacks.log 2>&1
for m in dfm5 dfm5c mlp_ctx_adv dfm3_csi; do python3 design_policy.py $m 0 > logs/v4_policy_$m.log 2>&1; done
python3 run_security.py closedloop_v4 dfm5,dfm5c,mlp_ctx_adv,dfm3_csi > logs/v4_cl.log 2>&1
python3 run_hw_v4.py > logs/v4_hw.log 2>&1
python3 run_final.py AG 0 1 dfm5,mlp_ctx_adv 0-1 > logs/v4_ag.log 2>&1
python3 run_classical.py AG > logs/v4_ag_classical.log 2>&1
python3 run_gbdt_aca.py AG > logs/v4_ag_gbdt.log 2>&1
python3 cost_v4.py > logs/v4_cost.log 2>&1
python3 run_loeo_v4.py > logs/v4_loeo.log 2>&1
echo V4B_DONE
