#!/bin/bash
# Builds the v26 reproduction package (code, configs, checkpoints, per-frame scores, results, extval).
set -e
W=/home/claude/work; P=/tmp/pkg_v26/DeltaFiLM_reproduction_v26
rm -rf /tmp/pkg_v26 && mkdir -p $P && cd $W
cp *.py *.sh final_config.json $P/
cp -r dfv2 extval $P/
cp repro/README_REPRODUCE.md repro/LIVE_EXPERIMENT.md repro/requirements.txt repro/run_all.sh repro/HISTORY.txt $P/
mkdir -p $P/tools && cp repro/tools/relocate.py $P/tools/
mkdir -p $P/reference_tables && cp -r paper_v19/tables paper_v19/supp_tables $P/reference_tables/ && mkdir -p $P/paper_v19 && cp -r paper_v19/tables $P/paper_v19/
mkdir -p $P/logs && cp logs/*.log $P/logs/ 2>/dev/null || true
# results: everything small, plus the large items the paper needs
mkdir -p $P/res
find res -maxdepth 1 -type f -exec cp {} $P/res/ \;
cp -r res/tables res/onnx_v7 res/wide_env_v23 res/repro_v26 $P/res/
mkdir -p $P/res/ckpt && cp -r res/ckpt/HY $P/res/ckpt/
mkdir -p $P/res/fcnc_v18 && cp res/fcnc_v18/*.json res/fcnc_v18/*.pt $P/res/fcnc_v18/
mkdir -p $P/res/ckpt/val_v19 && cp res/ckpt/val_v19/*.pt $P/res/ckpt/val_v19/
mkdir -p $P/res/scores/HY
for m in pearson cnn fcn litenp neuralpred dfm3_csi mlp_ctx mlp_ctx_aca dfm5 dfm2i dfm6c dfm6c_late dfm6c_nofilm mlp6c bl14_wide cnn_tuned litenp_tuned fcn_tuned dfm7c dfm7c_rsa dfm7c_cap dfmM3 dfmM5 dfmB dfmBe mlp mlp_ctx_adv npw_age dfm5_noaca; do cp res/scores/HY/${m}_s*.npz res/scores/HY/${m}_s*.json $P/res/scores/HY/ 2>/dev/null || cp res/scores/HY/${m}*.npz $P/res/scores/HY/ 2>/dev/null || true; done
mkdir -p $P/res/security && find res/security -maxdepth 1 -type f -exec cp {} $P/res/security/ \;
cp -r res/security/eqfar res/security/sigattack res/security/stream_v10 res/security/ext_falsealert_v15 $P/res/security/ && mkdir -p $P/res/security/stream_v9 && cp res/security/stream_v9/*_{pearson,npw_age,neuralpred,fcn,litenp,dfm6c,dfm2i,mlp_ctx,dfm3_csi,cnn}_none.npz $P/res/security/stream_v9/ 2>/dev/null || true
for d in stream_v7 stream_v8 stream_v9; do mkdir -p $P/res/security/$d; cp res/security/$d/*.json $P/res/security/$d/ 2>/dev/null || true; done
mkdir -p $P/res/syn && cp res/syn/*.json $P/res/syn/ && cp -r res/syn/ckpt res/syn/scores $P/res/syn/
mkdir -p $P/res_ext && cp -r res_ext/smoke $P/res_ext/ && rm -rf $P/res_ext/smoke/ckpt_B
cp -r res_ext/zenodo14212401 res_ext/zenodo14212401_bl14 $P/res_ext/ && mkdir -p $P/res_ext/zenodo14212401_v21 && cp res_ext/zenodo14212401_v21/summary.json $P/res_ext/zenodo14212401_v21/ && mkdir -p $P/res_ext/zenodo14212401_v23 && cp res_ext/zenodo14212401_v23/summary.json $P/res_ext/zenodo14212401_v23/ && mkdir -p $P/res_ext/zenodo14212401_v26 && cp res_ext/zenodo14212401_v26/summary.json $P/res_ext/zenodo14212401_v26/ && mkdir -p $P/res_ext/zenodo14212401_v20 && cp res_ext/zenodo14212401_v20/summary.json $P/res_ext/zenodo14212401_v20/ && rm -f $P/res_ext/zenodo14212401/cache/packs.pkl $P/res_ext/zenodo14212401/cache/trainB.pkl
find $P -name __pycache__ -prune -exec rm -rf {} \;
cd $P && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt
cd /tmp/pkg_v26 && mkdir -p $W/deliver_v26 && rm -f $W/deliver_v26/DeltaFiLM_v26_repro_*.zip $W/deliver_v26/DeltaFiLM_v26_reproduction_package.zip && zip -qr $W/deliver_v26/DeltaFiLM_v26_repro_core.zip DeltaFiLM_reproduction_v26 -x "DeltaFiLM_reproduction_v26/res/scores/*" && zip -qr $W/deliver_v26/DeltaFiLM_v26_repro_scores.zip DeltaFiLM_reproduction_v26/res/scores
ls -la $W/deliver_v26/*.zip; du -sh $P; wc -l $P/SHA256SUMS.txt
