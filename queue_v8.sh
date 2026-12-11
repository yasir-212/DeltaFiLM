#!/bin/bash
cd /home/claude/work
while pgrep -f "run_final.py HY 0 1 dfm2i" > /dev/null; do sleep 15; done
echo "== lock $(date)"; [ -f res/policy_selected_lock_dfm2i.json ] || python3 design_lock_v6.py dfm2i
echo "== eqfar $(date)"; python3 floor_v5.py compute dfm2i,dfm5_noaca
python3 eqfar_loco_v8.py dfm2i,dfm5_noaca
echo "== sig phys $(date)"; python3 sigattack_v7.py phys dfm2i,dfm5_noaca
python3 sigattack_v7.py report_phys dfm6c,mlp6c,dfm5,mlp_ctx_adv,mlp_ctx,dfm3_csi,cnn,dfm2i,dfm5_noaca
echo "== stream fresh $(date)"
M=dfm6c,dfm2i,mlp6c,dfm5,mlp_ctx,dfm3_csi,cnn
python3 stream_v8.py val fresh $M; python3 stream_v8.py test fresh $M
for q in ver1 ver0.5 ver0.25; do echo "== stream $q $(date)"; python3 stream_v8.py val $q $M; python3 stream_v8.py test $q $M; done
echo "== mixed security $(date)"; PROTO=mixed python3 floor_v5.py compute dfm6c,mlp6c,dfm5,dfm2i,dfm3_csi,mlp_ctx,mlp_ctx_adv,cnn,dfm5_noaca
echo "== noisefloor v8 $(date)"; python3 noisefloor_v8.py dfm6c
echo "== done $(date)"
