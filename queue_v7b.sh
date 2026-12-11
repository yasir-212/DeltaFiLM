#!/bin/bash
cd /home/claude/work
while ! grep -q online-done logs/online_v7.log 2>/dev/null; do sleep 15; done
echo "== sig phys $(date)"
python3 sigattack_v7.py phys dfm6c,mlp6c,dfm3_csi,mlp_ctx_adv,dfm5,mlp_ctx,cnn
python3 sigattack_v7.py report_phys dfm6c,mlp6c,dfm3_csi,mlp_ctx_adv,dfm5,mlp_ctx,cnn
echo "== syn train $(date)"
python3 syn_v7.py train dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn 0-2
echo "== syn eval $(date)"
python3 syn_v7.py eval dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn
python3 syn_v7.py report dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn
echo "== done $(date)"
