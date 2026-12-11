# Notes on the external validation (not part of the hashed pre-registration)

- **Status at freezing (see `PREREG_SHA256.txt`).** The target data set (IEEE DataPort
  doi:10.21227/m754-py34) needs a DataPort subscription and had not been obtained.
- **Sets screened and rejected.** Before the protocol was written, three other public CSI sets were
  screened only for format suitability. None is used, and none influenced any rule:
  - a spoofing data set (fachu000), without per-frame ESP32 LLTF CSI with transmitter MACs;
  - a Zenodo data set, which turned out to be IEEE 802.15.4 radio data;
  - OpenCSI, whose timestamps cannot be used to build reference ages.
- **Pipeline checks.**
  - `smoke_convert.py` and `res_ext/smoke/` exercise the pipeline end to end on ORIGINAL test
    captures, rewritten in a different CSV schema (57 bins, timestamps in seconds).
  - The smoke run uses a 1-epoch training budget for Arm B (`EXTVAL_SMOKE=1`).
  - Its numbers are a plumbing check only, never a result.
  - In every smoke stream, the C2* attacked AUC of DeltaFiLM-C stays at or above its certified floor F,
    as Theorem 2 requires.
- **Running it.**
  ```
  python3 extval/run_extval.py --data /path/to/unzipped/dataset --tag multitx
  ```
  This takes about 0.5-2 h for Arm A and 2-6 h for Arm B on 2-4 CPU cores, depending on size.

## Run on an independent public dataset (2026-12-04)

- The protocol was applied once, with unchanged frozen files, to the Home part of Zenodo
  doi:10.5281/zenodo.14212401. The recording group differs from the paper's, the receiver is an ESP32-S2,
  and the transmitters are commercial devices.
- The deviations (format adapter, reboot split, resumable driver) were recorded before any detector ran:
  `res_ext/zenodo14212401/deviations.md`.
- Results: `res_ext/zenodo14212401/`, typeset by `tables_ext_v12.py`.
- Pre-registered hypotheses under P_mixed:
  - H1, H2 and H3 hold in Arm A and Arm B.
  - On the five P_short streams, H3 holds and H1/H2 do not (all detectors are at ceiling).
- The DataPort multi-transmitter set (10.21227/m754-py34) remains to be run when it can be downloaded.
