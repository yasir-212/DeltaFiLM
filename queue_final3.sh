#!/bin/sh
export OMP_NUM_THREADS=2
cd /home/claude/work
python3 run_final.py HY 0 1 dfm3,dfm3_csi,mlp_ctx_aca 0-4
python3 run_gbdt_aca.py HY > logs/gbdt_aca.log 2>&1
python3 run_final.py HY 0 1 dfm3_noaca 0-2
python3 design_policy.py dfm3 0 > logs/policy_design.log 2>&1
python3 run_security.py attacks_v3 > logs/sec_attacks_v3.log 2>&1
python3 run_security.py hardware_v3 > logs/sec_hw_v3.log 2>&1
python3 run_security.py closedloop_v3 > logs/sec_cl_v3.log 2>&1
python3 run_final.py HY 0 1 fcn 0-2
python3 run_loeo.py > logs/loeo_v3.log 2>&1
python3 run_final.py AG 0 1 dfm3,mlp_ctx_aca 0-1
python3 run_gbdt_aca.py AG > logs/gbdt_aca_ag.log 2>&1
echo FINAL3_DONE
