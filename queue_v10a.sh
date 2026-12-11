#!/bin/bash
cd /home/claude/work
NTH=1 python3 stream_v10_run.py val dfm6c,dfm2i,mlp_ctx,dfm3_csi,cnn
NTH=1 python3 stream_v10_run.py test dfm6c
NTH=1 python3 stream_v10_run.py test dfm2i,mlp_ctx,dfm3_csi,cnn
for L in l10 l30 burst; do NTH=1 python3 stream_v10_run.py test dfm6c $L; done
echo "== v10 done $(date)"
