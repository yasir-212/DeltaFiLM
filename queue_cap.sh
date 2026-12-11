#!/bin/sh
export OMP_NUM_THREADS=2 MAXSTEPS=120 VALOUT=/home/claude/work/res/val_v4_cap.csv CKSUB=val_v4_cap
cd /home/claude/work
python3 val_v4.py dfm4_r,dfm4_adv,cert_adv 0-1 > logs/val_cap.log 2>&1
python3 val_v4.py mlp_h128,mlp_h256,mlp_h512,mlp_h3 0-1 > logs/val_cap_mlp.log 2>&1
python3 val_v4_short.py dfm4_r,dfm4_adv,cert_adv,mlp_h128,mlp_h256,mlp_h512,mlp_h3 > logs/val_cap_short.log 2>&1
echo DONE
