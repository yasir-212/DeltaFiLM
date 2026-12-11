#!/bin/sh
# Sequential job queue (one process at a time: concurrent torch processes are ~30x slower on this VM).
export OMP_NUM_THREADS=2
cd /home/claude/work
python3 run_final.py HY 0 1 dfm,dfm_csi 0-4
python3 run_final.py HY 0 1 mlp_ctx,mlp 0-4
python3 run_final.py HY 0 1 litenp 0-4
python3 run_final.py HY 0 1 dfm_concat,dfm_film,dfm_film3,dfm_age,dfm_norel,dfm_diffonly,dfm_stdconv 0-2
python3 run_final.py HY 0 1 fcn 0-2
echo QUEUE_DONE
