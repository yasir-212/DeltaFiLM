# DeltaFiLM reproduction package (Computer Networks submission, revision v26)

This package regenerates every number, table and figure in the manuscript (a single self-contained file; proofs and implementation details are its Appendices A-C). It has
three levels:
- from saved results (minutes);
- from saved per-frame scores and checkpoints (about one hour);
- from raw data (one to two CPU days).

It also contains the pre-registered external-validation pipeline (`extval/`).

## Quick check: Tables 4, 5, 6 and 9 in one command

```
python3 recompute_tables_v26.py
```

This recomputes every cell of Tables 4, 5, 6 and 9 of the manuscript from the shipped per-frame scores
(`res/scores/HY/`, `res/security/eqfar/`, `res/security/sigattack/`) and the shipped test labels
(`res/repro_v26/labels.npz`). It needs neither the dataset nor training nor a GPU, runs in about 30 s on two
CPU cores, prints each recomputed table and lists every cell that differs from the typeset table
(`PAPER=<folder with main_v19.tex, fusion_v26.tex, range_v26.tex, cert_v8.tex>`, default `paper_v19/tables`). In the shipped copy,
all 305 cells agree (Table 4: 160, Table 5: 70, Table 6: 30, Table 9: 45). Parameter counts are read from the checkpoints. The wider-range, joint and external
IBP and corner floors of Table 6 and four rows of Table 9 (over-the-air power, alone and with timing) are results whose per-pair or per-draw values are not shipped.
The script reads their saved estimates (`wide_env_v23.json`, `ibp_wide_v26.json`, `ibp_v26.json`, `res_ext/*_v23|_v26/summary.json`, `noisefloor_v8.json`,
`cert_ibp_v9.json`) and, for Table 9, applies the stated 0.5-point McDiarmid deviation. Re-running those
Monte-Carlo stages takes the Level 2 scripts below.

## 0. Setup

The package ships as two archives that unpack into the same folder:
- `DeltaFiLM_v18_repro_core.zip`: code, configurations, checkpoints, results and `extval/`;
- `DeltaFiLM_v18_repro_scores.zip`: per-frame scores in `res/scores/HY/`, needed for Levels 2 and 3.


```
sha256sum -c --quiet SHA256SUMS.txt      # integrity of every shipped file (run before relocating)
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt          # exact versions used for the paper
python3 tools/relocate.py                # rewrites the absolute root used by the scripts to this folder
export DFV2_DATA=/path/to/dataset        # IEEE DataPort 10.21227/2j1g-h736, folders ExperimentalTrainingDataset/ and ExperimentalTestDataset/
```

Hardware used for every reported run:
- an Intel Xeon server CPU (the cloud instance used for this revision reports 2.30 GHz; earlier runs used
  instances of the same family);
- PyTorch CPU threads set per script (2 by default);
- no GPU.

Seeds are fixed in every script: 0-4 for the five-seed ensembles, 0 for pair sampling.

## 1. Level 1: tables and figures from saved results

`bash run_all.sh tables` re-typesets the main-paper tables and Fig. 7 from `res/` and compares each
regenerated table byte by byte with the submitted one (`reference_tables/`). In a clean unpacked copy, all
regenerated tables were identical. The table below maps every other item to its script.

| Paper item | Script (function) | Inputs in `res/` |
|---|---|---|
| Table 1 (threat model) | text only | - |
| Table 2 (main comparison) | `tables_v8.py` (`main`) | `tables/main_*_seeds.csv`, `security/eqfar/loco_all_v10.json` |
| Table 3 (fusion and certified floors) | `tables_v8.py` (`fusion`) | `tables/v8_*`, `security/eqfar/loco_v8.json`, `security/sigattack/report_phys.json` |
| Table 4 (security, all detectors incl. six published baselines) | `tables_v14.py` (`security`) | `security/attacks_v4.csv`, `security/sigattack/*_phys.npz`, `security/eqfar/loco_v8.json`, `security/eqfar/loco_all_v10.json` |
| Table 5 (timing and over-the-air certificates) | `tables_v8.py` (`cert`), `cert_ibp_v9.py` | `security/eqfar/loco_v8.json`, `security/sigattack/*` |
| Table 6 (closed-loop AP operation, all detectors) | `tables_v14.py` (`op`) | `security/report_v10.json` |
| Table 7 (external validation, incl. ROC-based equal-FAR detection; rows marked ‡ added after the pre-registered run) | `tables_v15.py` (`ext`) | `res_ext/zenodo14212401/`, `res_ext/zenodo14212401_bl14/`, `analyses_v15.json` |
| Table 8 (robustness: resampling units, closed loop at equal FAR) | `analyses_v15.py`, `tables_v15.py` (`robust`) | `analyses_v15.json` |
| Table B.8 (configurations) | `final_config.json` | - |
| Fig. 7 (closed loop, all detectors) | `delays_v14.py`, `fig_closedloop_v14.py` | `security/report_v10.json`, `security/stream_v9/`, `syn/longrun_v9.json`, `security/stale_anchor_v10.json` |
| Figs. 1, 3, 4 (system, architecture, deployment) | TikZ in the LaTeX source | - |
| Fig. 2 (timing confound) | `fig_confound_v13.py` | dataset |
| Fig. 5 (per-capture AUC vs separation) | `fig_quad_v14.py perdist` | `scores/HY` |
| Fig. 6 (DET, attack ladder, AUC vs age, gain over CNN-Siamese) | `fig_quad_v14.py legend,det,robust,aging,surface` | `scores/HY` (incl. `bl14_wide.npz`), `security/attacks_v4.csv` |
| Fig. 8 (closed-loop stream excerpt, three detectors) | `fig_op_v14.py` | checkpoints, dataset |
| Numbers quoted in Sections 8-9 | `tables_v8.py` (`mixed`, `ota`, `sig`, `attacks`), `tables_v10.py` (`op_full`, `loss`), `tables_stale_v10.py`, `syn_v7.py`, `run_hw_v5.py`, `cost_final.py`, `ap_bench_v9.py`, `calib_transfer_v10.py` | `security/`, `syn/`, `tables/` |

## 2. Level 2: re-score from checkpoints and per-frame scores

`bash run_all.sh score`:
- recomputes the equal-FAR leave-one-capture-out results (`eqfar_all_v10.py`), the certified floors and
  C2* (`floor_v5.py`, `cert_auc_floor.py`, `cert_ibp_v9.py`), and the mixed-traffic replay
  (`stream_v10_run.py`, `report_v10.py`);
- uses the shipped checkpoints `res/ckpt/HY/` and per-frame scores `res/scores/HY/`.

## 3. Level 3: from raw data

`bash run_all.sh train` re-trains every detector with `run_final.py HY 0 1 <methods> 0-4`, then runs
Level 2 and Level 1.

Per-seed CPU training times on the hardware above:

| Detector | Time per seed |
|---|---|
| DeltaFiLM-C | 123 s |
| DeltaFiLM-I | 172 s |
| DeltaFiLM (capability-aware) | 255 s |
| CNN-Siamese | 499 s |
| DeltaFiLM-CSI | 93 s |
| Pair-MLP+ctx | 10 s |

The frozen configuration is `final_config.json`. Its hash log is in `res/CONFIG_LOCK.txt` where present.
Superseded configurations are kept under `res/final_config_*_superseded.json` for transparency.

## 4. Pre-registered external validation (`extval/`)

- `extval/PROTOCOL.md` fixes every rule before any external data is opened. Its SHA-256, and those of
  `load_multitx.py` and `run_extval.py`, are in `extval/PREREG_SHA256.txt`.
- `python3 extval/run_extval.py --selftest` checks the loader against the paper's own loader. It
  rewrites two original captures in a generic schema and requires identical arrays and identical AUCs.
  It needs the original dataset (`DFV2_DATA`).
- `extval/EXTVAL_NOTES.md` records the status at freezing and the smoke test (`res_ext/smoke/`).
- `python3 extval/run_extval.py --data <folder> --tag <name>` runs both arms:
  - **Arm A:** frozen checkpoints, zero-shot.
  - **Arm B:** frozen recipes re-trained on external training groups.
  - Results go to `res_ext/<name>/`.

### 4.1 The external run reported in the paper (Section 9.5, Appendix C)

Data: Zenodo doi:10.5281/zenodo.14212401 (CC BY-NC 4.0), Home part. `res_ext/zenodo14212401/deviations.md`
lists, before any detector was run:
- the format adapter (`extval/adapters/split_csi_columns.py`);
- the split at a receiver reboot;
- the resumable driver (`extval/run_chunked.py`).

```
mkdir -p ext && curl -L -o ext/data.zip "https://zenodo.org/records/14212401/files/CSI_data_and_scripts.zip?download=1"
for f in csi_app_home_test csi_app_home_training; do
  unzip -p ext/data.zip CSI_data_and_scripts/Home/$f.csv | python3 -I extval/adapters/split_csi_columns.py - ext/conv/Home $f
done
python3 extval/run_chunked.py --data ext/conv --tag zenodo14212401_rerun   # repeat until it prints DONE
```

- The shipped `res_ext/zenodo14212401/cache/` holds every per-stream score.
- `streams.csv`, `summary.csv`, `tests.json` and `counts.json` are the reported results.

## 5. Published baselines added in revision v14

Every comparison in Tables 4, 6 and 7 and Figs. 5-8 now includes the six re-implemented published detectors
(Pearson, NP age-whitened, NeuralPred, LiteNP-Net, CNN-Siamese, FCN-Siamese). They run through the unchanged attack,
replay and external-validation code via thin adapters; no model, threshold rule or protocol changed.

| Item | Script | Output |
|---|---|---|
| score adapters (NP, NeuralPred, Pearson) | `baselines_v14.py` | - |
| attacks (Table 4) | `run_baselines_v14.py fcn litenp npw_age neuralpred` | rows appended to `security/attacks_v4.csv` |
| signal-level attack | `run_sig_bl_v14.py pearson,npw_age,neuralpred,litenp`, `run_sig_fcn_v14.py` | `security/sigattack/<m>_phys.npz` |
| closed-loop replay (Table 6, Fig. 7) | `stream_bl_v14.py val|test <m,...>`, then `report_v10.py <m,...>` | `security/stream_v9/`, `security/report_v10.json` |
| wide-age scores (Fig. 6c) | `compute_wide_v14.py wide` | `scores/HY/bl14_wide.npz` |
| external test (Table 7) | `extval_bl_v14.py` | `res_ext/zenodo14212401_bl14/` |

The pre-registered external results in `res_ext/zenodo14212401/` are untouched. The added baselines use the same
packs, group split, Arm-B training split and transferred thresholds, and their rows are marked as added after the
pre-registered run.

## 6. Analyses added in revision v15

| Item | Script | Output |
|---|---|---|
| per-capture evidence gap, resampling-unit sensitivity, external equal-FAR detection, closed loop at equal FAR | `analyses_v15.py` | `res/analyses_v15.json` |
| false alerts and realized FAR on real impostor-free traffic of the 24 external stations (frozen pipeline, same k_b) | `ext_falsealert_v15.py 0 1` | `res/security/ext_falsealert_v15/*.json` |

## 7. Development history

The 28 test captures were used more than once during development. The paper discloses this, and
`final_config.json` records each revision. The external-validation pipeline exists to give an untouched test.


## 7. Changes in revision v16

The manuscript was shortened to 29 pages. Four figures of v15 were removed or merged (system overview, timing confound, per-capture AUC, stream excerpt), and the 2x2 comparison figure became the one-row Fig. 3. The numbers in the paper are unchanged except where listed below.

| Item in v16 | Script | Inputs / outputs |
|---|---|---|
| Fig. 3 (DET, attack ladder, AUC vs age) | `fig_quad_v16.py trio` | `scores/HY` (incl. `bl14_wide.npz`), `security/attacks_v4.csv` -> `paper_v16/figures/fig_trio.pdf` |
| Fig. 4 (closed loop, all detectors) | `fig_closedloop_v16.py` | as Fig. 7 of v15 -> `paper_v16/figures/fig_closedloop_v14.pdf` |
| Table 6 (rows: anchored q = 1, 0.75, 0.5; anchor-first q = 0.75, 0.5; chain q = 0.5; all other detectors) | `tables_v16.py op` | `security/report_v10.json` -> `op_v16.tex` |
| Table 8 (external column: two-way cluster-robust CI, station x impostor transmitter) | `analyses_v16.py`, `tables_v16.py robust` | `res_ext/zenodo14212401*/` (needs `cache/packs.pkl`, rebuilt by `extval/run_extval.py`) -> `res/analyses_v16.json`, `robust_v16.tex` |

`analyses_v16.py` regresses the per-stream AUC difference (DeltaFiLM-C minus each detector) on a constant and reports the two-way cluster-robust interval of Cameron, Gelbach and Miller (2011) and a transmitter-level multi-membership interval, both floored at the independence variance, with t quantiles on G-1 = 6 and T-1 = 9 degrees of freedom. The shipped `res/analyses_v16.json` lets `tables_v16.py robust` run without the external packs.


## 8. Changes in revision v17

All eight figures of v15 are back, redrawn compactly, and the manuscript still has 29 pages. No number changed.

| Item in v17 | Script | Output |
|---|---|---|
| Fig. 5 (per-capture AUC vs separation, legend shared with Fig. 6) | `fig_quad_v17.py perdist` | `paper_v17/figures/fig_perdist.pdf` |
| Fig. 6 (DET, attack ladder, AUC vs age, gain over CNN-Siamese) | `fig_quad_v17.py det,robust,aging,surface` (legend: `fig_quad_v15.py legend`) | `paper_v17/figures/fig_{det,robust,aging,gain}.pdf` |
| Fig. 8 (closed-loop stream excerpt, three detectors) | `fig_op_v17.py` (same stream and data as `fig_op_v14.py`, smaller canvas) | `paper_v17/figures/fig_op_stream.pdf` |
| Figs. 1 and 2 (system, timing confound) | TikZ in the source, `fig_confound.pdf` from v15 | unchanged |
| Table 6 (all maintenance rows: anchored q = 1, 0.75, 0.5; anchor-first q = 0.75, 0.5; chain q = 0.75, 0.5, 0.25; all other detectors) | `tables_v17.py op` | `op_v17.tex` |


## 9. Changes in revision v18

| Item in v18 | Script | Inputs / outputs |
|---|---|---|
| Sec. 9.4, exploratory certified head on the frozen FCN-Siamese (added after the pre-registered run) | `fcnc_v18.py all` | FCN-Siamese checkpoints `res/ckpt/HY/fcn_s{0,1,2}.pt`, benchmark data, external packs -> `res/fcnc_v18/{head_s*.pt, train.json, bench_short.json, ext_mixed.json}` |
| Sec. 9.3, anchored abstention share (1-q)^k with k = floor(A_op/T) | none (closed form) | compared with `security/report_v10.json` (anchored, q = 0.25, 0.5, 0.75) |
| App. B, detectors not shown in Table 2 | `tables_v8.py` seed tables | `res/tables/HY/main_short_seeds.csv`, `v8_short_seeds.csv` |

`fcnc_v18.py` trains only the 5-16-16-1 evidence head (3 seeds, one per FCN-Siamese seed) with the DeltaFiLM-C recipe and reports the clean AUC, the C2* AUC, the certified floor and ROC detection at 1% FAR. The shipped JSON files hold the numbers quoted in the paper.


## 10. Changes in revision v19 (response to the deep review)

Numbers from earlier revisions are unchanged. New results come from the scripts below. Table and figure numbers refer to v19 (Table 1 notation, Table 2 threat model, Table 3 benign detection, Table 4 fusion rule, Table 5 attacks, Table 6 channel emulation, Table 7 certificates, Table 8 closed loop, Table 9 external, Table 10 robustness).

| Item in v19 | Script | Inputs / outputs |
|---|---|---|
| Validation search for the published baselines (same criterion family as our own design studies) | `tune_bl_v19.py` | training/validation captures -> `res/val_v19_bl.csv`, `res/ckpt/val_v19/` |
| Tuned rows of Table 3 | `run_final.py HY ... {litenp,cnn,fcn}_tuned`, `analyze.py` (PREFIX=v19tuned), `tuned_eval_v19.py`, `tables_v19_main.py` | `res/scores/HY/*_tuned_s*.npz` -> `res/tables/HY/v19tuned_*`, `res/tuned_v19.json`, `main_v19.tex` |
| Two-way cluster-robust benchmark inference (environment x separation, t with 3 df, wild cluster bootstrap) and pre-registered T2 column | `analyses_v19.py`, `tables_v19_robust.py`, `tables_v19_ext.py` | `res/security/eqfar/*.npz`, `res/scores/HY`, `res_ext/*/summary.csv` -> `res/analyses_v19.json`, `robust_v19.tex`, `ext_v19.tex` |
| Channel emulation attack C5 (Table 6) | `csi_emul_v19.py`, `tables_v19_emul.py` | benchmark test captures, ensembles -> `res/security/csi_emul_v19.json`, `emul_v19.tex` |
| Closed-loop seed spread (Sec. 9.3) | `stream_v19_seeds.py` (MSEED=1..4), `report_v19_seeds.py` | -> `res/security/stream_v19_seeds/s*/` (not shipped, 177 MB), `res/security/report_v19_seeds.json` |
| Block-flag dependence (Sec. 9.3) | `analyses_v19_c.py` | `res/security/stream_v9/*_dfm6c_none.npz` -> `res/analyses_v19_c.json` |
| Table 5 without group rows, Table 8 without the redundant columns | `tables_v19_sec.py`, `tables_v19_op.py` | `security_v14.tex`, `op_v17.tex` -> `security_v19.tex`, `op_v19.tex` |
| Figs. 5-8 at reduced height, DeltaFiLM-I added to Fig. 7b | `fig_quad_v19.py`, `fig_op_v19.py`, `fig_closedloop_v19.py` | `paper_v19/figures/` |


## 11. Changes in revision v20 (response to the 85/100 pre-submission review)

All v20 analyses were added after the v19 test results and are exploratory. Their settings were fixed in the script headers before they were run. No earlier number changed. Table and figure numbers are those of v19.

| Item in v20 | Script | Inputs / outputs |
|---|---|---|
| Sec. 9.1, live front end (AGC gain and 8-bit requantization, extra estimation noise, interference bursts, attacker EVM), settings `live` and `severe`, C2* on top, LOCO 1% thresholds | `impair_v20.py live|severe m1,...` | benchmark test captures, ensembles -> `res/security/impair_v20.json` |
| Sec. 9.3, certified station alerts (Theorem 3(ii)): impostor rejections replaced by the IBP indicator over ages [5, 20] ms (0.25-ms cells), and a worst-over-the-air-step stress test | `cert_alert_v20.py dfm6c` (CELL=0.25) | test streams, seed-0 model -> `res/security/cert_alert_v20.json` (soundness gap >= 0 is checked and stored) |
| Sec. 9.1, station alerts under channel emulation (C5), anchored, q = 1, 0.75, 0.5 | `c5_alert_v20.py`, `c5_alert_v20_b.py` | -> `res/security/c5_alert_v20.json`, `c5_alert_v20_b.json` |
| App. B, sixth design round (not adopted): receiver-shift augmentation and capability-aware timing loss | `train_v20.py`, `queue_v20.sh`, `ext_v20.py`, `csi_emul_v20.py` | validation record `res/val_v20.json`, checkpoints `res/ckpt/HY/dfm7c*`, scores `res/scores/HY/dfm7c*`, external `res_ext/zenodo14212401_v20/summary.json`, timing certificate key `dfm7c_cap|timing|A20|W1` in `res/security/sigattack/cert_ibp_v9.json` |
| Table 8 with merged configuration column | `tables_v20_op.py` | `op_v19.tex` -> `op_v20.tex` |


## 12. Changes in revision v21 (response to the 8.1/10 review)

The monotone baseline was added after the v20 results (exploratory). Its settings are fixed in the script headers. No earlier number changed. Table numbers refer to v21 (Table 1 is the new prior-work table, so all later tables shift by one).

| Item in v21 | Script | Inputs / outputs |
|---|---|---|
| Monotone-in-evidence fusion DeltaFiLM-M (Table 5, Sec. 8.2) | `dfv2/models.py` (`MonoDeltaFiLM`, registry `monofilm`), `train_mono_v21.py <w> <n> 0-4 dfmM3|dfmM5` | training captures -> `res/scores/HY/dfmM*_s*.{npz,json}`, `res/ckpt/HY/dfmM*_s*.pt` |
| Clean, C2* and corner-certified scores (same candidates and rng as `floor_v5`) | `mono_eval_v21.py dfmM3,dfmM5` | -> `res/security/eqfar/dfmM*.npz`, `res/mono_v21.json` |
| LOCO detection at 1% FAR (clean, C2*, certified) | `eqfar_loco_v8.py dfmM3,dfmM5,dfm6c` | -> `res/security/eqfar/loco_v8.json` |
| Two-way tests DeltaFiLM-C vs monotone (F, C2*, clean) | `mono_stats_v21.py` | -> `res/mono_v21_stats.json` |
| Table 5 rows | `tables_v21_fusion.py` | `fusion_v8.tex` -> `fusion_v21.tex` (the lifted variant is reported in the text) |
| Training compute (App. B) | logged `train_sec` / `seconds` in `res/scores/*/*.json`, `res/syn/scores`, `res_ext` | 176 runs, 11.9 h |


## 13. Changes in revision v22 (closing the remaining weaknesses)

| Item in v22 | Script | Inputs / outputs |
|---|---|---|
| Zero-shot external evaluation of the monotone baselines (Arm A, P_mixed): clean, C2* and corner-certified AUC per stream | `ext_mono_v21.py dfmM3,dfmM5` | frozen `extval/run_extval.py`, `res_ext/zenodo14212401/cache/packs.pkl` -> `res_ext/zenodo14212401_v21/summary.json` |
| External two-way tests (station x impostor transmitter) and Fisher combination with the benchmark (certificate and C2* vs monotone, benign gain vs DeltaFiLM-I) | `ext_mono_stats_v21.py` | -> `res/mono_v21_ext_stats.json` |
| External C2* difference to the published detectors (two-way CI) | `analyses_v16.py` (unchanged) | `res/analyses_v16.json` |
| Proposition 1(iv) (optimal certified fusion) | proof in Appendix A | -- |
| Protocol for a live over-the-air test with the frozen pipeline | `LIVE_EXPERIMENT.md` | -- |

## 14. Changes in revision v23 (second-round review, 8.6/10)

| Item in v23 | Script | Inputs / outputs |
|---|---|---|
| Power offsets beyond the evidence set (|D| up to 9, 15, 20, 30 dB): attacked AUC of DeltaFiLM-C, DeltaFiLM-M (plain and lifted), DeltaFiLM, conventional DeltaFiLM and Pair-MLP+ctx; corner certificate of DeltaFiLM-M over each widened set and without a bound; pair-by-pair check that the DeltaFiLM-C floor holds | `wide_env_v23.py dfm6c,dfmM3,dfmM5,dfm5,dfm5_noaca,mlp_ctx` then `wide_env_v23.py summary <same list>` | same captures, rng and 64 legitimate candidates as `floor_v5.py` -> `res/wide_env_v23/<name>.npz`, `res/wide_env_v23.json` |
| Corner certificate of DeltaFiLM-M for a receiver-limited range (|D| <= 45, 60 dB) | `wide_env_v23_rx.py dfmM3,dfmM5` (after the summary) | appends `F_corner45`, `F_corner60` to `res/wide_env_v23.json` |
| Table 10 row of DeltaFiLM-M (Arm A, P_mixed): clean and C2* AUC, ROC-based P_D at an equal 1% FAR, corner floor | `ext_mono_v23.py dfmM3,dfmM5` | frozen `extval/run_extval.py`, `res_ext/zenodo14212401/cache/packs.pkl` -> `res_ext/zenodo14212401_v23/summary.json` |
| Frame-level false rejections behind the single false alert (323 of 119,867 decisions at q = 0.5) | inline sum over `res/security/ext_falsealert_v15/*.json` (key `q/0.5/rejections`) | -- |
| Largest clean AUC of a published detector in the ensemble evaluation (0.973, tuned CNN-Siamese) | five-seed mean of `res/scores/HY/cnn_tuned_s*.npz` (key `short|<capture>`), per-capture AUC averaged | -- |
| External FCN-Siamese comparison: signed-rank p (0.0026) and two-way CI | `res_ext/zenodo14212401_bl14/tests.json`, Table 11 (`analyses_v16.py`) | -- |

## 15. Changes in revision v24 (multi-reviewer check)

| Item in v24 | Script | Inputs / outputs |
|---|---|---|
| Verification of the full pre-registration record (protocol, loader, runner, frozen configuration, 35 checkpoints) | `python extval/verify_prereg.py` | `extval/PREREG_SHA256.txt`, `res/final_config_v18_before_v19.json` (the configuration frozen at pre-registration; `final_config.json` later only gained entries for detectors added after the external run, and the script checks that every pre-registered entry is unchanged) |
| Unbounded corner certificate of DeltaFiLM-M at saturation (0.22 and 0.24; v23 reported 0.45 and 0.31, computed at e = -100 in scaled units, which is not yet the limit) | `wide_env_v24_inf.py dfmM3,dfmM5` | updates `F_cornerinf` in `res/wide_env_v23.json` (old value kept as `F_cornerinf_v23_lim100`) |
| External equal-FAR detection under C2* with two-way intervals (DeltaFiLM-C minus FCN-Siamese, CNN-Siamese, DeltaFiLM-I: -9.9, -6.9, -3.8 points, all intervals include zero) | `analyses_v16.py` (unchanged) | `res/analyses_v16.json`, key `pd_c2` |
| Significance of the pre-registered hypotheses (H1 Holm p = 0.99, H2 signed-rank p = 0.76, H3 Holm p = 0.006) | `res_ext/zenodo14212401/tests.json` (H1, H3); H2 from `streams.csv` (Wilcoxon of `cert_floor` of dfm6c minus `auc` of cnn over the 15 Arm A, P_mixed streams) | -- |

## 16. Changes in revision v26 (round-3 review, 8.8/10)

| Item in v26 | Script | Inputs / outputs |
|---|---|---|
| One command for every cell of Tables 4, 5 and 9 (P2-5; Table 6 added in section 17) | `python3 recompute_tables_v26.py` | test labels `res/repro_v26/labels.npz` (`export_labels_v26.py`, needs the dataset once); per-pair continuous-age bounds `res/security/sigattack/timing_bounds_v26.npz` (`SAVE=1 CELL=0.25 AENV=20 python3 cert_ibp_v9.py dfm6c timing`) |
| Paired DeltaFiLM-C minus DeltaFiLM-I intervals, clean and under C2*, two-way cluster-robust (P1-1) | `paired_ci_v26.py` | `res/paired_ci_v26.json` |
| IBP-certified DeltaFiLM (P2-1, P2-4): DeltaFiLM trained with interval bound propagation over a CSI ball (eps = 0.01) of both frames and the bounding box of E (`dfmB`), and over the box only (`dfmBe`, training variant) | `train_ibp_v26.py`, `dfv2/ibp.py` | `res/ckpt/HY/dfmB*_s*.pt`, `res/scores/HY/dfmB*_s*.npz` |
| Benchmark evaluation of the IBP detectors (clean, C2*, IBP floors over B(E), the joint set and the CSI ball alone; post-hoc IBP floor of the uncertified DeltaFiLM) | `ibp_eval_v26.py dfmB,dfmBe,dfm5`, then `eqfar_loco_v8.py dfmB,dfmBe` | `res/security/eqfar/dfmB*.npz`, `res/security/eqfar/dfm5_ibp.npz`, `res/ibp_v26.json`, `res/security/eqfar/loco_v8.json` |
| Statistics of the certificate comparison (DeltaFiLM-C minus each IBP variant: clean, C2*, floor; two-way cluster-robust) | `ibp_stats_v26.py dfmB,dfmBe`, `paired_ci_v26.py dfm6c dfmBe` (paired detection) | `res/ibp_stats_v26.json`, `res/paired_ci_v26_dfm6c_dfmBe.json` |
| External comparison and one-sided Fisher pooling with the benchmark | `ext_ibp_stats_v26.py dfmB,dfmBe` | `res/ibp_ext_stats_v26.json` |
| Exploratory wide-range box floors (offsets up to 30 and 60 dB), per capture, paired against the range-free floor of DeltaFiLM-C, external replication and Fisher pooling (Table 6 and Sec. 7.2) | `ibp_wide_v26.py dfmB,dfmBe`, `ext_ibp_wide_v26.py dfmBe,dfmB` | `res/ibp_wide_v26.json`, `res/ibp_wide_stats_v26.json`, `res/ibp_wide_ext_v26.json` |
| External rows (exploratory, frozen pipeline) | `ext_ibp_v26.py dfmB,dfmBe` | `res_ext/zenodo14212401_v26/summary.json` |

Results of the IBP detectors (benchmark, five-seed ensembles; DeltaFiLM-C for reference: clean 0.9855, C2* 0.9826,
F 0.9820, P_D 84.8 / 81.6, certified 81.3):

| | clean AUC | P_mixed | C2* AUC | P_D clean / C2* | F over B(E) | F joint (CSI ball + box) | F CSI ball only | external clean / C2* / floor |
|---|---|---|---|---|---|---|---|---|
| dfmB (CSI ball eps 0.01 + box) | 0.9819 | 0.8251 | 0.9782 | 80.9 / 76.4 | 0.9781 | 0.9306 | 0.9432 (does not cover C2*) | 0.976 / 0.941 / 0.941 |
| dfmBe (box only) | 0.9854 | 0.8358 | 0.9816 | 85.7 / 82.1 | 0.9800 | -- | -- | 0.981 / 0.955 / 0.952 |

DeltaFiLM-C minus dfmBe: floor +0.0019 (23/28 captures), external +0.0037 (all statistics in res/ibp_stats_v26.json,
res/ibp_ext_stats_v26.json and res/paired_ci_v26_dfm6c_dfmBe.json). Box floors with offsets up to
+-30 / +-60 dB: dfmB 0.977 / 0.972, dfmBe 0.974 / 0.958 (DeltaFiLM-C needs no range: 0.982). Post-hoc IBP on the
uncertified DeltaFiLM (dfm5) gives only F = 0.786 against its C2* AUC 0.980, so the IBP detectors must be IBP-trained.

At +-30 dB (as a step attenuator allows), DeltaFiLM-C's range-free floor (0.982) exceeds the box-only IBP bound (0.974)
by 0.0081 AUC on all 28 captures (two-way CI [0.0005, 0.0157]) and by 0.010 on 12 of 15 external streams; Fisher
p = 0.011 (exploratory).

## 17. Changes after the round-4 review (8.9/10)

No new training run and no new evaluation. All numbers below were already in the saved results of section 16; the
round-4 changes move them into the manuscript in a checkable form.

| Item | Script | Inputs / outputs |
|---|---|---|
| Table 6, certified AUC floors against C2* as the attacker's power range grows (+-9, +-30, +-60 dB, unbounded; external Arm A, P_mixed), with the assumption of each bound (P2-1, P2-2) | `python3 recompute_tables_v26.py` (function `table6`) | `res/security/eqfar/{dfm6c,dfmM3,dfmB,dfmBe}.npz` (+-9 dB column, recomputed), `res/wide_env_v23.json` (corner bounds), `res/ibp_wide_v26.json` (box bounds), `res/ibp_v26.json` (joint and CSI-ball bounds), `res_ext/zenodo14212401/streams.csv`, `res_ext/zenodo14212401_v23/summary.json`, `res_ext/zenodo14212401_v26/summary.json` (external floors) -> `paper_v19/tables/range_v26.tex` |
| Box-only DeltaFiLM-IBP against DeltaFiLM-C (Sec. 7.2, Tables 5 and 11, round-4 response P1-1): floor difference +0.0019 on 23 of 28 captures, its paired two-way interval, and paired detection under C2* | `ibp_stats_v26.py dfmBe`, `paired_ci_v26.py dfm6c dfmBe`, `ext_ibp_stats_v26.py dfmBe` | `res/ibp_stats_v26.json`, `res/paired_ci_v26_dfm6c_dfmBe.json`, `res/ibp_ext_stats_v26.json` |
| Sec. 7.2, floor difference at +-30 dB (+0.0081, CI [0.0005, 0.0157], 28 of 28 captures; external +0.0103 on 12 of 15 streams; Fisher p = 0.011) | `ibp_wide_v26.py dfmBe`, `ext_ibp_wide_v26.py dfmBe` | `res/ibp_wide_stats_v26.json`, `res/ibp_wide_ext_v26.json` |
| External rows of the alternative certified fusions in Table 11 | `ext_mono_v23.py dfmM3`, `ext_ibp_v26.py dfmB,dfmBe` | `res_ext/zenodo14212401_v23/summary.json`, `res_ext/zenodo14212401_v26/summary.json` |

Table numbers in this section refer to the submitted manuscript (Table 4 benign detection, Table 5 fusion rule,
Table 6 power range, Table 7 attacks, Table 8 channel emulation, Table 9 certificates, Table 10 closed loop,
Table 11 external, Table 12 robustness).
