# External validation on Zenodo 10.5281/zenodo.14212401: deviations and notes

All of this was written before any detector was run on these data. At the time of writing, no score,
AUC or plot of the external data had been computed. The only things examined so far are listed below.
Frozen file hashes are unchanged (SHA-256 prefixes: PROTOCOL.md, load_multitx.py, run_extval.py = 11c828837d0a47c2 0b241e4a4d2c681b dc2efc7848ddc741 ).

## Data set

- **Record:** "A Multi-Day, Multi-Floor, Multi-Environment 2.4 GHz Wi-Fi CSI Dataset for Fingerprint-Based
  Indoor Positioning and Temporal Stability Analysis", Zenodo 10.5281/zenodo.14212401 (CC BY-NC 4.0).
- **Independence:** it was recorded by a different group, in a residence spanning three floors, on two
  separate days.
- **Hardware:**
  - receiver: an ESP32-S2 in passive sniffing mode, on channel 7;
  - transmitters: commercial Wi-Fi devices (access points and clients), not LoPy4 boards.
- **Why this set:** the primary target (IEEE DataPort 10.21227/m754-py34) cannot be downloaded from
  this environment, because DataPort requires a login. PROTOCOL.md Sec. 2 allows "any other independent
  ESP32 LLTF capture set ... processed by exactly the same rules and reported separately".
- **The Lab part of the record is not used**, by the protocol's own rule (Sec. 4.6): it contains a single
  transmitter MAC (5,769,240 frames from B0:BE:76:50:80:67), so no impostor stream can be formed.

## Examined before running (counts only)

- Column layout and the `len` field: 128 / 256 / 384.
- Only 128 CSI columns are stored per frame.
- Per-MAC frame counts and median inter-frame intervals of the Home test file: 8C:15:C7:4E:17:90 has
  80,748 frames at a 4.1 ms median, and about ten further MACs have at least 300 frames.
- The single-MAC content of the Lab file.

## Deviations

- **D1 (format adapter, `extval/adapters/split_csi_columns.py`, SHA-256 prefix a6675ac7963c35d3).**
  - The export stores the CSI array in 128 float columns CSI_DATA1..CSI_DATA128 rather than one list
    column, which the frozen loader cannot read.
  - The adapter writes the generic schema (mac, local_timestamp, rssi, noise_floor, csi_data) with the
    stored 128 int8 values. These are the 64-bin LLTF in ESP32 buffer order for every frame type, so this
    is the layout the frozen loader maps to the paper's 51 subcarriers.
  - The adapter changes no value and selects no row. Of 608,187 rows, 2 were dropped as non-integer.
- **D2 (one clock per file).** The frozen loader assumes one timestamp clock per file. The Home training
  file contains one board reboot (local_timestamp restarts), so the adapter writes the two sessions as
  separate recordings. Without D2, frames of the two sessions would interleave in time.
- **Resulting recordings (= groups):**
  - csi_app_home_test_s00
  - csi_app_home_training_s00
  - csi_app_home_training_s01

  With three groups, Arm B runs with one group each for train, validation and test (Sec. 5.3).
- **Execution (D3).** The machine restarts the session's processes and caps a command at 10 minutes.
  The first two background runs (Arms A and B started separately) were killed by a restart before
  producing any score.
  - The evaluation therefore runs through \`extval/run_chunked.py\`. This is a resumable driver that calls
    the frozen functions of run_extval.py and caches their per-stream outputs on disk: scores, C2*
    scores, certified floors, transferred thresholds and Arm-B checkpoints.
  - It then calls the frozen evaluate() and summarise() in run_extval.main() order.
  - It changes no rule and no number.

## Added after the run

- **Cache spot check.** The driver's cache was checked against the frozen functions. Fresh calls to
  ens_score, ens_adaptive and ens_cert_floor recomputed 21 cached outputs (3 streams × 4 detectors), and
  every one matched exactly (max |diff| = 0).
- **Pre-registered hypotheses (tests.json):**

  | Setting | H1 | H2 | H3 |
  |---|---|---|---|
  | Arm A, P_mixed | true | true | true |
  | Arm B, P_mixed | true | true | true |
  | Arm A, P_short | false | false | true |
  | Arm A on the Arm-B test recording, P_mixed | true | false | true |

  Every outcome is reported in Supplement S7.3.
