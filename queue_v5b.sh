#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while ! grep -q V5_DONE logs/v5_eqfar.log 2>/dev/null; do sleep 20; done
python3 design_policy.py dfm6c 0 > logs/v5_policy_dfm6c.log 2>&1
python3 design_policy.py mlp6c 0 > logs/v5_policy_mlp6c.log 2>&1
python3 run_security.py closedloop_v4 dfm6c,mlp6c > logs/v5_cl.log 2>&1
python3 run_hw_v5.py > logs/v5_hw.log 2>&1
python3 cost_v5.py > logs/v5_cost.log 2>&1
python3 run_loeo_v5.py > logs/v5_loeo.log 2>&1
echo V5B_DONE >> logs/v5_loeo.log
