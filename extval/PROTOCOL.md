# DeltaFiLM external validation: pre-registered protocol (v1)

Status: frozen before any external data was obtained or opened. The SHA-256 of this file and of the
two scripts it names are recorded in `PREREG_SHA256.txt`, which is created at the same moment. Any later
change to this file or to the scripts invalidates the pre-registration and must be reported as a deviation,
with its reason, next to every number it affects.

## 1. Purpose

The paper's development history used the 28 test captures of IEEE DataPort 10.21227/2j1g-h736 more than
once (disclosed in the paper). This protocol evaluates the *frozen* detectors on CSI recorded by a
different group, with different transmitters, rooms and sessions, which has never been used for any
design, selection, threshold or hyper-parameter choice.

## 2. External data

Primary: IEEE DataPort multi-transmitter ESP32 CSI recordings (doi:10.21227/m754-py34), as downloaded by
the authors. Any other independent ESP32 LLTF capture set (e.g., new measurements by the authors) is
processed by exactly the same rules and reported separately.

No file of the external set is opened, plotted or summarised before `PREREG_SHA256.txt` exists. The loader
prints only the counts listed in Sec. 4 before the evaluation runs.

## 3. Detectors (all frozen)

Names follow the paper. Keys refer to `final_config.json`.

| Paper name | key | seeds |
|---|---|---|
| Pearson correlation (training-free) | pearson | - |
| CNN-Siamese | cnn | 5 |
| DeltaFiLM-CSI | dfm3_csi | 5 |
| Pair-MLP+ctx, conventional | mlp_ctx | 5 |
| Pair-MLP+ctx, capability-aware | mlp_ctx_aca | 5 |
| DeltaFiLM (capability-aware) | dfm5 | 5 |
| DeltaFiLM-I | dfm2i | 5 |
| DeltaFiLM-C | dfm6c | 5 |

Every learned detector is the five-seed ensemble (mean score) used in the paper.

**Arm A (zero-shot, primary).** The checkpoints in `res/ckpt/HY/` are applied unchanged. Nothing is
re-trained, re-normalised or re-selected on external data. This is the primary test.

**Arm B (re-trained, secondary).** Each frozen recipe (architecture, loss, epochs, step budget, early-stopping
rule, augmentation) is re-trained on the external training groups only (Sec. 5.3), seeds 0-2. It measures
whether the recipe, not just the weights, transfers. No recipe parameter may change.

## 4. Pre-processing (fixed rules, no inspection-driven choices)

1. **Rows.** Rows whose CSI field is not a list of integers in [-128, 127] of a supported length are
   dropped and counted.
2. **Subcarriers.** Only the 51 subcarrier indices used by the paper are kept,
   k in {-26..-1} U {+2..+26}, so every feature has identical meaning in both data sets.
   - 128/256/384 int8 values: the first 128 are the 64-bin LLTF in ESP32 FFT order, mapped exactly as in
     `dfv2/data.py`.
   - 114 values: 57 bins k = -28..+28.
   - 112 values: 56 bins k = -28..-1, +1..+28.
   - 106 values: 53 bins k = -26..+26.
   - 104 values: 52 bins k = -26..-1, +1..+26.
   - 102 values: the 51 paper bins in order.
   - Pairs are read in ESP32 order (imag, real). All neural detectors use amplitudes only, which are
     invariant to this order.
3. **Fields.** MAC, timestamp, RSSI and noise floor are found by column name (aliases in `load_multitx.py`).
   A header-less ESP32-CSI-Tool row (`CSI_DATA,...`) uses the field layout of `dfv2/data.py`.
   - If no noise-floor column exists, the per-recording median RSSI minus 30 dB is used as the noise
     floor (SNR offset only).
   - This fallback is reported, because the context features then carry relative, not absolute, SNR.
4. **Time.**
   - A column name containing `us` or equal to `local_timestamp` is microseconds.
   - Otherwise the unit is inferred from magnitude:
     - float values with a fractional part and max < 1e10 are seconds;
     - values in [1e11, 1e14) are milliseconds;
     - values >= 1e14 are microseconds;
     - integer values < 1e11 are microseconds.
   - 32-bit wraps are unwrapped.
5. **Duplicates.** Per MAC, a frame closer than half of that MAC's median inter-frame interval to the
   previous frame of the same MAC is dropped. This is the paper's Ts/2 retransmission rule, with Ts
   estimated instead of known.
6. **Recordings.** A recording is one file. If a receiver column exists, it is one (file, receiver) pair.
   - A transmitter is any MAC with at least 100 frames in the recording after step 5.
   - A grouping key for leave-one-group-out is taken, in this order, from:
     - a `room`/`environment`/`scenario`/`location` column;
     - the shallowest sub-directory level below the root at which the files' paths differ.
     If there is none, the group is the recording.

## 5. Test construction

### 5.1 Legitimate/impostor roles

For each recording, the transmitters are sorted by MAC string. For each k:
- Bob is TX_k;
- Mallory is TX_(k+1 mod n);
- the merged stream is Bob and Mallory frames in their common time span.

This gives n ordered pairs per recording (2 when n = 2). A pair needs at least 50 frames of each transmitter in the common span. The MAC is ground truth only; detectors never
see it, exactly as in the paper.

### 5.2 Pairs

The paper's protocols are applied to each merged stream with the paper's code (`dfv2/pairs.py`, seed 0):
- **P_mixed (primary):** age-matched [5, 100] ms, K = 12.
- **P_short:** [5, 15) ms.
- **P_wide:** [5, 400] ms, K = 40, used only if P_mixed yields fewer than 50 pairs of either class for the stream.

Each stream is capped at 5,000 pairs per class (`max_per_class`, seed 0) so that the adaptive attack stays
tractable. A stream enters the summary if it has at least 50 impostor and 50 legitimate pairs under the protocol.

### 5.3 Groups for Arm B and for transferred thresholds

The groups (Sec. 4.6) are sorted by name and assigned deterministically (numpy seed 0 permutation):
- 60% of groups to train;
- 20% to validation;
- 20% to test.

Arm B trains on train groups, selects checkpoints on validation groups by the paper's rule for each
recipe, and is scored on test groups only. Arm A is scored on all groups and, separately, on the Arm-B
test groups. With fewer than 3 groups, Arm B is not run, and this is reported.
Counts are n_test = max(1, round(0.2 n)), n_val = max(1, round(0.2 n)), and the rest is train.

## 6. Metrics and decisions

Per stream:
- AUC;
- P_D at FAR 1% and 5%;
- under the detector-adaptive power attack C2* (`dfv2/train.py: adaptive_scores` logic applied to the
  ensemble mean, K = 64 legitimate candidates plus the -9..+9 dB grid), the attacked AUC;
- for DeltaFiLM-C, the certified AUC floor F (impostor CSI term against full legitimate scores).

Thresholds, two variants, both reported:
- **(T1) transferred:** the paper's thresholds from the original legitimate validation pairs, unchanged.
  This is a fully frozen deployment.
- **(T2) leave-one-group-out conformal:** the (1-FAR) quantile of legitimate scores of all other groups.
  No attacker data is used.

Summaries:
- mean over streams with 95% bootstrap CIs (10,000 resamples over groups);
- paired Wilcoxon signed-rank tests over streams, DeltaFiLM-C against each other detector, two-sided,
  Holm-corrected over the seven comparisons.

Pre-stated hypotheses (Arm A, P_mixed):
- **H1.** DeltaFiLM-C attacked AUC under C2* exceeds the attacked AUC of every power-using baseline.
- **H2.** DeltaFiLM-C certified floor F exceeds the clean AUC of CNN-Siamese and of Pearson.
- **H3.** DeltaFiLM-C clean AUC is not lower than DeltaFiLM-I clean AUC by more than 0.01.

All three are reported whether they hold or not. Every detector's numbers are reported, including those
where a baseline wins.

## 7. Outputs

`res_ext/<dataset>/`:
- `streams.csv`: one row per stream x detector x protocol x arm;
- `summary.csv`;
- `tests.json`: Wilcoxon, Holm and bootstrap results;
- `counts.json`: rows parsed, dropped, recordings, transmitters, streams and pairs;
- `deviations.md`: empty unless a rule could not be applied as written.

## 8. Self-test (run before external data, does not touch it)

`run_extval.py --selftest` converts two original test captures into a generic CSV schema, passes them
through the external loader and checks that:
- the CSI, RSSI, noise and timestamps match `dfv2.data.load_capture(dedup=False)` exactly;
- the Arm-A AUC of every detector on the converted Bob->Mallory stream equals the AUC from the paper's
  own pipeline on the same pairs.
