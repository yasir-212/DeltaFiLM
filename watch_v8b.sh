#!/bin/bash
cd /home/claude/work
while ! grep -q "== done" logs/watch_v8.log 2>/dev/null; do sleep 20; done
echo "== longrun $(date)"; DUR=1800 python3 syn_longrun_v8.py
echo "== ap bench $(date)"; python3 ap_bench_v8.py
echo "== all done $(date)"
