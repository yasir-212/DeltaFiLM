#!/bin/bash
cd /home/claude/work
while pgrep -f queue_v8c.sh > /dev/null; do sleep 15; done
echo "== ap bench $(date)"; python3 ap_bench_v8.py
echo "== mixed security $(date)"; PROTO=mixed SUBSAMPLE=0.2 python3 floor_v5.py compute dfm6c,dfm2i,mlp_ctx,dfm3_csi,cnn
echo "== all done $(date)"
