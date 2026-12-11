#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
python3 run_final.py HY 0 1 dfm4 0-4
python3 run_final.py HY 0 1 dfm4_noaca 0-2
python3 design_policy.py dfm4 0 > logs/policy_design_v31.log 2>&1
python3 run_security.py attacks_v3 > logs/sec_attacks_v31.log 2>&1
python3 run_security.py hardware_v3 > logs/sec_hw_v31.log 2>&1
python3 run_security.py closedloop_v3 > logs/sec_cl_v31.log 2>&1
python3 run_final.py HY 0 1 fcn 0-2
python3 run_final.py HY 0 1 dfm4_concat,dfm4_film,dfm4_norel,dfm4_diff,dfm4_nodense,dfm4_std 0-2
python3 run_security.py ablation_power > logs/sec_abl_v31.log 2>&1
python3 run_final.py AG 0 1 dfm4,mlp_ctx_aca 0-1
python3 run_gbdt_aca.py AG > logs/gbdt_aca_ag.log 2>&1
python3 cost_v3.py > logs/cost_v3.log 2>&1
python3 run_loeo.py > logs/loeo_v31.log 2>&1
echo V31_DONE
