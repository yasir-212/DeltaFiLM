#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
while kill -0 571 2>/dev/null; do sleep 10; done
python3 run_final.py HY 0 1 dfm,dfm_csi 0-4
python3 run_final.py HY 0 1 mlp_ctx,mlp 0-4
python3 run_final.py HY 0 1 litenp 0-4
python3 run_final.py HY 0 1 fcn 0-2
python3 run_security.py attacks > logs/sec_attacks.log 2>&1
python3 run_security.py hardware > logs/sec_hw.log 2>&1
python3 run_security.py closedloop > logs/sec_cl.log 2>&1
python3 run_final.py HY 0 1 dfm_concat,dfm_film,dfm_film3,dfm_age,dfm_norel,dfm_diffonly,dfm_stdconv 0-2
python3 run_loeo.py > logs/loeo.log 2>&1
python3 run_final.py AG 0 1 dfm,dfm_csi,cnn,mlp_ctx 0-1
python3 run_classical.py AG > logs/classical_ag.log 2>&1
echo QUEUE2_DONE
