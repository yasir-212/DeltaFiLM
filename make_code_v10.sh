#!/bin/bash
# code and results archive for v9 (builds on the v8 archive)
cd /home/claude/work
rm -rf /tmp/code_v10 && mkdir -p /tmp/code_v10 && cd /tmp/code_v10
unzip -q /home/claude/work/deliver_v9/DeltaFiLM_v9_code_and_results.zip
cd /home/claude/work
for f in stream_v9.py stream_v9_run.py report_v9.py syn_longrun_v9.py syn_proto_v9.py cert_ibp_v9.py film_norm_v9.py \
         tables_v9.py tables_v8.py ap_bench_v9.py fig_op_v9.py queue_v9a.sh make_source_v9.py; do cp $f /tmp/code_v10/; done
mkdir -p /tmp/code_v10/res/security/stream_v9 /tmp/code_v10/res/security/sigattack /tmp/code_v10/res/syn /tmp/code_v10/logs
cp res/security/stream_v9/*.npz res/security/stream_v9/*.json /tmp/code_v10/res/security/stream_v9/
cp res/security/sigattack/cert_ibp_v9.json /tmp/code_v10/res/security/sigattack/
cp res/syn/longrun_v9.json res/syn/proto_v9.json /tmp/code_v10/res/syn/ 2>/dev/null
# long-run per-session parts are regenerated deterministically by syn_longrun_v9.py (not included)
cp res/film_norm_v9.json res/ap_bench_v9.json /tmp/code_v10/res/ 2>/dev/null
cp logs/queue_v9a.log logs/syn_longrun_v9.log logs/cert_ibp_joint.log /tmp/code_v10/logs/ 2>/dev/null
cp -r dfv2 /tmp/code_v10/ 2>/dev/null; find /tmp/code_v10 -name __pycache__ -prune -exec rm -rf {} \;
cd /home/claude/work
for f in stream_v10.py stream_v10_run.py report_v10.py syn_longrun_v10.py stale_anchor_v10.py calib_transfer_v10.py eqfar_all_v10.py tables_v10.py tables_stale_v10.py fig_closedloop_v10.py queue_v10a.sh make_source_v10.py make_code_v10.sh tables_v8.py tables_v9.py fig_op_v9.py; do cp $f /tmp/code_v10/; done
mkdir -p /tmp/code_v10/res/security/stream_v10 /tmp/code_v10/res/security/eqfar
cp res/security/stream_v10/*.npz /tmp/code_v10/res/security/stream_v10/
cp res/security/report_v10.json res/security/stale_anchor_v10.json res/security/calib_transfer_v10.json /tmp/code_v10/res/security/
cp res/security/eqfar/loco_all_v10.json /tmp/code_v10/res/security/eqfar/
cp res/syn/longrun_v10.json /tmp/code_v10/res/syn/ 2>/dev/null
cp logs/queue_v10a.log logs/syn_longrun_v10b.log logs/calib_transfer_v10.log /tmp/code_v10/logs/ 2>/dev/null
cd /tmp/code_v10 && rm -f /home/claude/work/deliver_v10/DeltaFiLM_v10_code_and_results.zip && zip -qr /home/claude/work/deliver_v10/DeltaFiLM_v10_code_and_results.zip . && ls -la /home/claude/work/deliver_v10/DeltaFiLM_v10_code_and_results.zip
