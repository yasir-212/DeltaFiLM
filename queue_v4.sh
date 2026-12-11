#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
python3 run_final.py HY 0 1 dfm5,dfm5c,mlp_ctx_adv 0-4 > logs/v4_main.log 2>&1
python3 run_classical.py HY > logs/v4_classical.log 2>&1
python3 run_gbdt_aca.py HY > logs/v4_gbdt_aca.log 2>&1
python3 run_pred.py final > logs/v4_pred.log 2>&1
python3 run_final.py HY 0 1 dfm5_randaca,dfm5_noaca,dfm5_nofilm,dfm5_concat,dfm5_nodense,dfm5_diff,dfm5_norel 0-2 > logs/v4_abl.log 2>&1
echo V4_TRAIN_DONE
