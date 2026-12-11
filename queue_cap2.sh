#!/bin/sh
export OMP_NUM_THREADS=2 MAXSTEPS=120 VALOUT=/home/claude/work/res/val_v4_cap.csv CKSUB=val_v4_cap
cd /home/claude/work
python3 val_v4.py dfm_adv_d256,dfm_adv_d512,cert_adv_d512 0-1 > logs/val_cap2.log 2>&1
python3 val_v4_short.py dfm_adv_d256,dfm_adv_d512,cert_adv_d512 > logs/val_cap2_short.log 2>&1
echo DONE
