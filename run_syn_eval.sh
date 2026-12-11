#!/bin/bash
cd /home/claude/work
while pgrep -f "syn_v7.py train" > /dev/null; do sleep 10; done
NTH=1 python3 syn_v7.py eval dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn
NTH=1 python3 syn_v7.py report dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn
echo syn-done
