#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 1681 2>/dev/null; do sleep 10; done
python3 run_security.py agethr > logs/sec_agethr.log 2>&1
python3 cost.py > logs/cost.log 2>&1
echo QUEUE5_DONE
