#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 1283 2>/dev/null; do sleep 15; done
python3 run_security.py attacks > logs/sec_attacks2.log 2>&1
python3 run_security.py confirm > logs/sec_confirm.log 2>&1
echo QUEUE4_DONE
