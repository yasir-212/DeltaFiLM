#!/bin/bash
cd /home/claude/work
M=dfm2i,mlp_ctx,dfm3_csi,cnn
NTH=1 python3 stream_v9_run.py val $M
NTH=1 python3 stream_v9_run.py test $M
for L in l10 l30 burst; do NTH=1 python3 stream_v9_run.py test dfm6c $L; done
echo "== real done $(date)"
