#!/bin/bash
# code and results archive for v9 (builds on the v8 archive)
cd /home/claude/work
rm -rf /tmp/code_v9 && mkdir -p /tmp/code_v9 && cd /tmp/code_v9
unzip -q /home/claude/work/deliver_v8/DeltaFiLM_v8_code_and_results.zip
cd /home/claude/work
for f in stream_v9.py stream_v9_run.py report_v9.py syn_longrun_v9.py syn_proto_v9.py cert_ibp_v9.py film_norm_v9.py \
         tables_v9.py tables_v8.py ap_bench_v9.py fig_op_v9.py queue_v9a.sh make_source_v9.py; do cp $f /tmp/code_v9/; done
mkdir -p /tmp/code_v9/res/security/stream_v9 /tmp/code_v9/res/security/sigattack /tmp/code_v9/res/syn /tmp/code_v9/logs
cp res/security/stream_v9/*.npz res/security/stream_v9/*.json /tmp/code_v9/res/security/stream_v9/
cp res/security/sigattack/cert_ibp_v9.json /tmp/code_v9/res/security/sigattack/
cp res/syn/longrun_v9.json res/syn/proto_v9.json /tmp/code_v9/res/syn/ 2>/dev/null
# long-run per-session parts are regenerated deterministically by syn_longrun_v9.py (not included)
cp res/film_norm_v9.json res/ap_bench_v9.json /tmp/code_v9/res/ 2>/dev/null
cp logs/queue_v9a.log logs/syn_longrun_v9.log logs/cert_ibp_joint.log /tmp/code_v9/logs/ 2>/dev/null
cp -r dfv2 /tmp/code_v9/ 2>/dev/null; find /tmp/code_v9 -name __pycache__ -prune -exec rm -rf {} \;
cd /tmp/code_v9 && rm -f /home/claude/work/deliver_v9/DeltaFiLM_v9_code_and_results.zip && zip -qr /home/claude/work/deliver_v9/DeltaFiLM_v9_code_and_results.zip . && ls -la /home/claude/work/deliver_v9/DeltaFiLM_v9_code_and_results.zip
