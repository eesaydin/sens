# SENS: Spatiotemporal Earthquake Neural Suite

**Reproducible earthquake forecasting experiments for the Marmara region of Turkey.**

[![tests](https://github.com/eesaydin/sens/actions/workflows/tests.yml/badge.svg)](https://github.com/eesaydin/sens/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

SENS is a research codebase that tests whether short-term (7 and 30 day)
earthquake forecasts for the Marmara Sea region of Turkey can beat simple
baselines when the evaluation is done honestly: chronological splits, no target
leakage, frozen models and preregistered hypotheses.

The project started with neural networks (LSTM and ConvLSTM). It now tests them
against statistical seismology models (ETAS) and simple baselines on equal
terms. The neural models are kept under `src/legacy/` for that comparison.

> **This is not an earthquake warning system.** No model here has shown reliable
> skill above standard seismological baselines. Every probability is an
> experimental score. Do not use this code or its outputs for public warnings,
> safety decisions or any claim that an earthquake is imminent. For official
> information see [AFAD](https://deprem.afad.gov.tr) and the
> [Kandilli Observatory](http://www.koeri.boun.edu.tr).

## Findings so far

| Line of work | Question | Result |
|---|---|---|
| **Legacy deep learning** (LSTM / ConvLSTM) | Can neural nets on catalog features predict M≥4 within 7 days? | An internal audit found target leakage, random splits of overlapping windows and a training/inference grid mismatch. The original scores are not valid. [Audit](reports/audit_2026-09-06/report.md) |
| **Causal classifiers** (`*-v2`) | With leakage fixed, do logistic / gradient-boosting models help? | Better Brier scores than the legacy models in 2024–2025. On new 2026 data, a simple past-rate baseline had a higher regional F1. [Report](reports/model_upgrade_2026-09-06/report.md) |
| **Fault-aware ETAS** (`*-v3`) | Does adding fault geometry and GNSS state to ETAS improve forecasts? | No superiority shown. Plain ETAS was best at 7 days; differences between models are small. [Report](reports/fault_v3/current/report.md) · [Design notes](reports/fault_v3/implementation.md) |
| **First prospective forecast** | How did the forecast issued on 2026-09-06 do? | No M≥4 in the 7 or 30 day window. One outcome is not evidence either way. [Evaluation](reports/t0_evaluation_2026-10-31/report.md) |
| **Tidal triggering** | Are Marmara earthquakes modulated by solid-earth tides? | No robust evidence. After blast removal: amplitude a ≈ 0.06, p ≈ 0.07. A confirmatory test on 2026+ data is preregistered. [Report](reports/tidal_2026-11-25/report.md) · [Preregistration](reports/tidal_holdout/PREREGISTRATION.md) |

The detailed reports are written in Turkish. Tables, file names and code are in
English.

## Repository layout

```text
.
├── main.py                    # CLI for the forecasting pipelines
├── configs/fault_v3.json      # Frozen protocol of the fault-aware ETAS experiment
├── src/
│   ├── forecasting/           # Causal AFAD classifier baselines (train-v2, predict-v2, evaluate-v2)
│   ├── fault_forecasting/     # Fault-aware ETAS pipeline (prepare/train/evaluate/predict/report-v3)
│   ├── tidal/                 # Tidal Coulomb stress, phase statistics, preregistered holdout
│   ├── cleaning/              # Probabilistic quarry/mine blast flagging
│   ├── legacy/                # Original LSTM / ConvLSTM line, kept for comparison only
│   └── config.py              # Shared paths and region bounds
├── tests/                     # unittest suite with synthetic data (no downloads)
├── reports/                   # Dated research reports, results and preregistrations
├── vendor/etas/               # Pinned copy of Mizrahi's ETAS (MIT), see vendor/etas-lock.json
├── data/README.md             # Data sources, terms and how to download them
└── models/README.md           # Model artifacts and how to regenerate them
```

## Installation

Python 3.12 is required.

```bash
git clone https://github.com/eesaydin/sens.git
cd sens
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt            # forecasting, ETAS and tidal pipelines
pip install -r requirements-legacy.txt     # optional: TensorFlow etc. for src/legacy and train-v2
```

`requirements.lock.txt` pins the full environment used for the published runs.

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Usage

No data ships with the repository. Download it first as described in
[`data/README.md`](data/README.md).

### Causal classifier baselines

```bash
python main.py fetch-eval-catalog --start 2004-01-01 --end 2026-01-01 --output data/raw/afad_historical_2004_2025
python main.py train-v2 --catalog data/raw/afad_historical_2004_2025/catalog.csv
python main.py predict-v2 --run models/experiments/<RUN> --date 2026-01-01 --complete-through 2026-01-01
python main.py evaluate-v2 --run models/experiments/<RUN> --catalog data/raw/afad_evaluation_2026/catalog.csv \
  --start 2026-04-01 --end 2026-09-01 --previously-inspected
```

How the evaluation is set up:

- Models are chosen on 2015–2017 and calibrated on January–September 2023. The alarm threshold is set on the last quarter of 2023.
- 2024–2025 and 2026 are reported as held-out comparisons.
- `--complete-through` states up to which date the catalog is complete.
- API errors are never read as "no earthquakes".

### Fault-aware ETAS

```bash
python main.py prepare-v3 --output data/processed/my_snapshot
python main.py train-v3   --prepared data/processed/my_snapshot --output models/fault_v3/my_run
python main.py evaluate-v3 --run models/fault_v3/my_run
python main.py predict-v3  --run models/fault_v3/my_run --date 2026-09-01
python main.py report-v3   --run models/fault_v3/my_run     # offline HTML + Markdown report
```

The design in brief:

- **Target:** AFAD-reported M≥4 within 7 or 30 days. This is not necessarily Mw.
- **Baselines:** a background-rate model, standard ETAS and the v2 classifiers.
- **Evaluation:** annual folds 2018–2026, each fitted only on earlier data. Calibration uses the year before the fold, with 30-day purge gaps at every boundary.
- **Fault model:** 10 km EFSM20 sections; IPGP local fault directions within 5 km of a mapped trace.
- **GNSS:** causal summaries with an assumed 14-day product latency. A gap in GNSS data is never treated as a quiet fault.

To make a timestamped prospective entry, refresh AFAD and predict immediately:

```bash
python main.py prepare-v3 --offline --refresh-afad --output data/processed/my_fresh_snapshot
python main.py predict-v3 --run models/fault_v3/my_run --prepared data/processed/my_fresh_snapshot --date now --mode prospective
```

A prospective forecast is only issued if all of these hold:

- source coverage is at most ten minutes old,
- the forecasting source code is byte-identical to the code that trained the run,
- every model artifact matches its recorded hash.

### Tidal triggering

```bash
python -m src.cleaning.blasts                          # flag likely quarry/mine blasts
python -m src.tidal.run --etas                         # stage 1 discovery analysis (~1 min)
python -m src.tidal.holdout --cutoff 2026-09-01        # preregistered confirmatory e-value test
```

The confirmatory test runs only on events from 2026 onward. Its code and data
hashes are frozen in the [preregistration](reports/tidal_holdout/PREREGISTRATION.md).
Do not edit the listed files without adding a dated addendum to it.

### Legacy LSTM / ConvLSTM

The original commands (`predict`, `predict-grid`, `map`, `backtest`,
`analyze-data`, `preprocess-*`, `train-lstm`, `train-convlstm`, `merge-data`,
`crawl`) are kept so that the audit can be reproduced. They are marked
`[legacy]` in `python main.py --help`. They contain the problems described in
the [audit](reports/audit_2026-09-06/report.md) and should not be used for new
work.

## Reproducibility

- **Hashes everywhere.** Each run records SHA-256 hashes of its input data,
  source code, environment and artifacts, and checks them before loading.
  Prepared data snapshots and finished runs are immutable.
- **Some source files are frozen.** The fault-aware ETAS forecasting files and
  the tidal holdout files are hash-locked by the published run and the
  preregistration. Changing them makes the existing run refuse to issue
  forecasts. Make changes in a new experiment instead.
- **Data drift.** AFAD revises events over time, so a fresh download may not be
  byte-identical to the one used in the reports.

## Data and acknowledgements

Earthquake catalogs:

- [AFAD](https://deprem.afad.gov.tr)
- [EMSC](https://www.emsc-csem.org) and [USGS](https://earthquake.usgs.gov) (used to check the T0 forecast window)

Fault data:

- [EFSM20](https://seismofaults.eu/efsm20data) (CC BY 4.0)
- [IPGP Marmara fault map](https://www.ipgp.fr/~delorme/marmara.php) (Armijo et al.)
- [GFZ Marmara Sea catalog](https://doi.org/10.5880/GFZ.4.2.2023.002) (Becker et al., 2023, CC BY 4.0)

Geodesy: GNSS time series from the [Nevada Geodetic Laboratory](https://geodesy.unr.edu/) (Blewitt et al., 2018).

Methods:

- ETAS implementation by [Leila Mizrahi](https://github.com/lmizrahi/etas) (MIT), vendored at a pinned commit
- Magnitude relations from [Tan (2021)](https://nhess.copernicus.org/articles/21/2059/2021/)
- Evaluation ideas from [CSEP](https://docs.cseptesting.org/concepts/evaluations.html)

See [`data/README.md`](data/README.md) for the terms of each source. No data is
redistributed here.

## Citation

If you use this code, please cite it with the metadata in [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The vendored ETAS
package keeps its own MIT license (`vendor/etas/LICENSE`). Third-party data
keeps its original terms.
