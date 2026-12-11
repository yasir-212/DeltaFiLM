#!/bin/bash
cd /home/claude/work
while [ ! -f res/security/stream_v7/test_dfm6c.json ]; do sleep 10; done
pkill -f "stream_v7.py test dfm6c,mlp6c"
sleep 2
CAL=online python3 stream_v7.py val mlp6c,dfm5,mlp_ctx,dfm3_csi,cnn
CAL=online python3 stream_v7.py test dfm6c,mlp6c,dfm5,mlp_ctx,dfm3_csi,cnn
echo online-done
