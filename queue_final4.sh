#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 446 2>/dev/null; do sleep 15; done
python3 cost_v3.py > logs/cost_v3.log 2>&1
echo FINAL4_DONE
