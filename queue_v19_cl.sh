#!/bin/bash
# wait for the CNN/LiteNP tuning study, then the closed-loop seed spread (val first, then test)
while kill -0 332 2>/dev/null; do sleep 20; done
cd /home/claude/work
for s in 1 2 3 4; do
  for m in dfm6c cnn dfm2i; do
    MSEED=$s NTH=1 python stream_v19_seeds.py val $m
    MSEED=$s NTH=1 python stream_v19_seeds.py test $m
  done
done
echo QUEUE_CL_DONE
