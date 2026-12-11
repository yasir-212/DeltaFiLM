#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
python3 run_final.py HY 0 1 mlp6c,dfm6c 0-4 > logs/v5_final.log 2>&1
echo TRAIN_DONE >> logs/v5_final.log
python3 run_sec_v4.py dfm6c,mlp6c > logs/v5_attacks.log 2>&1
python3 floor_v5.py compute dfm6c,mlp6c,dfm5c,dfm5,mlp_ctx_adv,dfm3_csi > logs/v5_eqfar.log 2>&1
echo V5_DONE >> logs/v5_eqfar.log
