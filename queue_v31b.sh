#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 1049 2>/dev/null; do sleep 15; done
python3 run_hw_v31.py > logs/hw_v31.log 2>&1
echo V31B_DONE
