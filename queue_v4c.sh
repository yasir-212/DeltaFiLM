#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while [ -d /proc/1537 ]; do sleep 20; done
python3 run_sec_v4.py dfm5_nofilm,dfm5_concat,dfm5_nodense,dfm5_diff,dfm5_norel > logs/v4_abl_attacks.log 2>&1
echo V4C_DONE >> logs/v4_abl_attacks.log
