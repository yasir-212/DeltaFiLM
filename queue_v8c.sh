#!/bin/bash
cd /home/claude/work
while pgrep -f "stream_v8.py test fresh" > /dev/null; do sleep 15; done
M=dfm6c,dfm2i,mlp_ctx,dfm3_csi,cnn
echo "== stream ver1 $(date)"; python3 stream_v8.py val ver1 $M; python3 stream_v8.py test ver1 $M
echo "== noisefloor v8 $(date)"; python3 noisefloor_v8.py dfm6c
echo "== mixed security $(date)"; PROTO=mixed SUBSAMPLE=0.2 python3 floor_v5.py compute dfm6c,dfm2i,mlp_ctx,dfm3_csi,cnn
echo "== stream ver0.25 $(date)"; python3 stream_v8.py val ver0.25 $M; python3 stream_v8.py test ver0.25 $M
echo "== ap bench $(date)"; python3 ap_bench_v8.py
echo "== longrun $(date)"; DUR=1800 python3 syn_longrun_v8.py
echo "== stream ver0.5 $(date)"; python3 stream_v8.py val ver0.5 dfm6c; python3 stream_v8.py test ver0.5 dfm6c
echo "== all done $(date)"
