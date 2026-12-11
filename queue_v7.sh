#!/bin/bash
cd /home/claude/work
while pgrep -f "run_final.py HY 0 1 dfm6c_nofilm" > /dev/null; do sleep 20; done
echo "== floor ablation $(date)"
python3 floor_v5.py compute dfm6c_nofilm,dfm6c_late
echo "== sigattack $(date)"
python3 sigattack_v7.py compute dfm6c,mlp6c,dfm5,mlp_ctx_adv,mlp_ctx,dfm3_csi,cnn
python3 sigattack_v7.py report dfm6c,mlp6c,dfm5,mlp_ctx_adv,mlp_ctx,dfm3_csi,cnn
echo "== lock design $(date)"
for m in mlp_ctx dfm3_csi cnn; do [ -f res/policy_selected_lock_$m.json ] || python3 design_lock_v6.py $m; done
echo "== stream val $(date)"
python3 stream_v7.py val dfm6c,mlp6c,dfm5,mlp_ctx,dfm3_csi,cnn
echo "== stream test $(date)"
python3 stream_v7.py test dfm6c,mlp6c,dfm5,mlp_ctx,dfm3_csi,cnn
echo "== syn train $(date)"
python3 syn_v7.py train dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn 0-2
echo "== syn eval $(date)"
python3 syn_v7.py eval dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn
python3 syn_v7.py report dfm6c,mlp6c,dfm5,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn
echo "== done $(date)"
