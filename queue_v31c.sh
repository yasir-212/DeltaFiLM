#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 1548 2>/dev/null; do sleep 15; done
python3 run_cl_grid.py > logs/cl_grid.log 2>&1
echo V31C_DONE
