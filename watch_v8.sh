#!/bin/bash
cd /home/claude/work
while ! grep -q "== mixed security" logs/queue_v8.log; do sleep 20; done
pkill -f queue_v8.sh; sleep 1; pkill -f "floor_v5.py compute"; sleep 2
echo "== mixed security (20% impostor subsample) $(date)"
PROTO=mixed SUBSAMPLE=0.2 python3 floor_v5.py compute dfm6c,dfm2i,mlp_ctx,dfm5,dfm3_csi,cnn,mlp6c,mlp_ctx_adv
echo "== noisefloor v8 $(date)"; python3 noisefloor_v8.py dfm6c
echo "== done $(date)"
