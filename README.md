# DeltaFiLM: certified CSI-based physical-layer authentication against power forgery

Reproduction package for the manuscript "Certified CSI-based physical-layer authentication against power forgery for Wi-Fi access points" (submitted to Elsevier *Computer Networks*).

It contains the code, configurations, trained checkpoints, per-frame scores, logs and the pre-registered external-validation protocol (`extval/`). Every number, table and figure of the manuscript can be regenerated from it.

## Quick check (about 30 s, no dataset, no training)

```
pip install -r requirements.txt
python3 tools/relocate.py           # points the scripts to this folder
python3 recompute_tables_v26.py     # recomputes every cell of Tables 4, 5, 6 and 9
```

The script prints each recomputed table and lists every cell that differs from the typeset table. All 305 cells agree.

To check the integrity of every shipped file, run `sha256sum -c --quiet SHA256SUMS.txt`.

## Full reproduction

`README_REPRODUCE.md` describes all three levels:
- from saved results (minutes);
- from saved per-frame scores and checkpoints (about one hour);
- from raw data (one to two CPU days).

It also maps every table and figure to its script.

## Data

The CSI datasets are public and are not redistributed here:
- **Benchmark:** Y. Guo, J. Zhang, Y.-W. P. Hong, *Wi-Fi channel state information dataset for mobile physical layer authentication*, IEEE DataPort, 2025, doi:10.21227/2j1g-h736. Set `DFV2_DATA` to its folder.
- **External testbed:** A. Brunello et al., Zenodo, 2024, doi:10.5281/zenodo.14212401.

## Layout

| Path | Contents |
|---|---|
| `*.py`, `dfv2/` | models, training, attacks, certificates, statistics, tables |
| `final_config.json` | every frozen setting |
| `res/ckpt/` | trained checkpoints (five seeds per detector) |
| `res/scores/` | per-frame scores of every test pair |
| `res/security/`, `res/*.json` | attack, certificate and closed-loop results |
| `res_ext/`, `extval/` | pre-registered external validation (protocol hashed before any external data was obtained) |
| `paper_v19/tables/` | the typeset tables that the quick check compares against |
