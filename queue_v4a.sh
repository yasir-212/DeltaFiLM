#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 184
192 2>/dev/null; do sleep 10; done
python3 val_v4.py cert_rich,cert_rich_p2 0-1 > logs/val_v4_rich.log 2>&1
echo DONE
