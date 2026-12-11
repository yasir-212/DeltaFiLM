#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 183 2>/dev/null; do sleep 10; done
python3 val_v3.py res/val_v3.csv "hyb_aca|deltafilm|{"ctx_mode":"split","dense":128}|0,1,2,3,4|0.5|1|0" "mlp_ctx_aca|mlp|{\"use_ctx\":true}|0,1,2,3,4|0.5|1|1" "hyb_aca|deltafilm|{"ctx_mode":"split","dense":128}|0,1,2,3,4|0.5|1|1" > logs/val_v3b.log 2>&1
echo V3B_DONE
