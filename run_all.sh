#!/bin/bash
# Usage: bash run_all.sh [tables|score|history|extval-selftest]   (see README_REPRODUCE.md)
#   tables  : re-typeset every table and redraw every figure from the shipped results (minutes)
#   score   : re-run the v8-v10 security, certificate and AP-replay stages from the shipped checkpoints
#   history : replay the complete command history (queue_*.sh in HISTORY.txt order), training included
set -e
cd "$(dirname "$0")"
LEVEL=${1:-tables}
replay() { for q in "$@"; do echo "== $q $(date)"; bash "$q"; done; }
if [ "$LEVEL" = "history" ]; then
  replay $(awk '{print $2}' HISTORY.txt)
  LEVEL=tables
fi
if [ "$LEVEL" = "score" ]; then
  replay queue_v8.sh queue_v8c.sh queue_v8d.sh queue_v9a.sh queue_v10a.sh
  LEVEL=tables
fi
if [ "$LEVEL" = "tables" ]; then
  mkdir -p paper_v8/tables paper_v8/supp_tables paper_v8/figures
  python3 tables_v8.py main fusion security cert mixed ota sig attacks > logs/tables_v8.log
  python3 tables_v10.py op op_full loss > logs/tables_v10.log
  python3 tables_stale_v10.py > logs/tables_stale_v10.log
  python3 fig_closedloop_v10.py > logs/fig_closedloop_v10.log
  python3 tables_ext_v12.py > logs/tables_ext_v12.log
  # v14: Tables 4, 6 and 7 with all six published baselines, and the v14 figures
  TABLES_OUT=paper_v8/tables python3 tables_v14.py ext > logs/tables_v14.log
  # v15: equal-FAR and resampling analyses (needs the dataset for the benchmark part), Table 7 with equal-FAR columns, Table 8
  if [ -n "$DFV2_DATA" ]; then python3 analyses_v15.py > logs/analyses_v15.log; fi
  TABLES_OUT=paper_v8/tables python3 tables_v15.py security op ext robust > logs/tables_v15.log
  mkdir -p paper_v14/figures paper_v15/figures
  python3 delays_v14.py > logs/delays_v14.log
  python3 fig_closedloop_v15.py > logs/fig_closedloop_v15.log
  if [ -n "$DFV2_DATA" ]; then python3 fig_quad_v15.py legend,robust,det,surface,aging,perdist > logs/fig_quad_v15.log; fi   # needs the dataset
  # v16: Table 6 rows (anchored operating curve), Table 8 with two-way cluster-robust CIs, Figs. 3 and 4
  if [ -f res_ext/zenodo14212401/cache/packs.pkl ]; then python3 analyses_v16.py > logs/analyses_v16.log; fi   # needs the external packs
  TABLES_OUT=paper_v8/tables python3 tables_v16.py security op ext robust > logs/tables_v16.log
  mkdir -p paper_v16/figures
  python3 fig_closedloop_v16.py > logs/fig_closedloop_v16.log
  if [ -n "$DFV2_DATA" ]; then python3 fig_quad_v16.py trio > logs/fig_quad_v16.log; fi   # needs the dataset
  # v17: all v15 figures restored in compact form, Table 6 with every maintenance row
  TABLES_OUT=paper_v8/tables python3 tables_v17.py op > logs/tables_v17.log
  mkdir -p paper_v17/figures
  if [ -n "$DFV2_DATA" ]; then python3 fig_quad_v17.py perdist,det,robust,aging,surface > logs/fig_quad_v17.log; python3 fig_op_v17.py > logs/fig_op_v17.log; fi   # need the dataset
  # v18 (exploratory): certified evidence head on the frozen FCN-Siamese (Section 9.4)
  if [ -n "$DFV2_DATA" ] && [ -f res_ext/zenodo14212401/cache/packs.pkl ]; then python3 fcnc_v18.py all > logs/fcnc_v18.log; fi   # needs both datasets
  # v19: review fixes. Baseline tuning study and tuned published baselines (training needs the dataset), environment-level
  # clustered statistics, pre-registered T2 column, channel emulation C5, closed-loop seed spread, block-flag dependence.
  if [ -n "$DFV2_DATA" ]; then
    NTH=1 python3 tune_bl_v19.py litenp_pub,litenp_l16,litenp_l32,cnn_pub,cnn_w2,cnn_w2e64,cnn_w4e64,cnn_bce 0-1 > logs/tune_bl_v19_a.log
    NTH=1 python3 tune_bl_v19.py fcn_pub,fcn_half,fcn_bce 0-0 > logs/tune_bl_v19_b.log
    python3 run_final.py HY 0 1 litenp_tuned,cnn_tuned 0-4 > logs/final_tuned_v19.log
    python3 run_final.py HY 0 1 fcn_tuned 0-2 > logs/final_fcn_tuned_v19.log
    PREFIX=v19tuned python3 analyze.py HY cnn_tuned litenp_tuned fcn_tuned cnn litenp fcn > logs/analyze_v19tuned.log
    python3 analyses_v19.py > logs/analyses_v19.log
    python3 tuned_eval_v19.py > logs/tuned_eval_v19.log
    NTH=1 python3 csi_emul_v19.py > logs/csi_emul_v19.log
    for s in 1 2 3 4; do for m in dfm6c cnn dfm2i; do MSEED=$s NTH=1 python3 stream_v19_seeds.py val $m; MSEED=$s NTH=1 python3 stream_v19_seeds.py test $m; done; done
  fi
  python3 analyses_v19_c.py > logs/analyses_v19_c.log
  python3 report_v19_seeds.py > logs/report_v19_seeds.log
  for t in main ext robust op emul sec; do TABLES_OUT=paper_v8/tables python3 tables_v19_$t.py > logs/tables_v19_$t.log; done
  mkdir -p paper_v19/figures
  python3 fig_closedloop_v19.py > logs/fig_closedloop_v19.log
  if [ -n "$DFV2_DATA" ]; then python3 fig_quad_v19.py det,robust,aging,surface,perdist > logs/fig_quad_v19.log; python3 fig_op_v19.py > logs/fig_op_v19.log; fi
  echo "== regenerated tables vs the submitted ones (reference_tables/):"
  for f in reference_tables/tables/*.tex reference_tables/supp_tables/*.tex; do
    g=paper_v8/${f#reference_tables/}
    [ -f "$g" ] || continue
    if cmp -s "$f" "$g"; then echo "  identical  $g"; else echo "  DIFFERS    $g"; fi
  done
fi
if [ "$LEVEL" = "extval-selftest" ]; then
  python3 extval/run_extval.py --selftest
fi
echo "done: $LEVEL"
