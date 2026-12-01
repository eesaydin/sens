# Models

Trained model files are not committed. They are large (about 1 GB for the
fault-aware ETAS run), and you can regenerate them with the commands in the main
README. Every run directory stores a `manifest.json` with the training data
hash, source code hash, environment versions and artifact hashes. A run refuses
to load if any of these no longer match.

The only file kept under version control is the record of the first
**prospective** forecast. It was issued before its outcome window and
evaluated afterwards in [`reports/t0_evaluation_2026-10-31`](../reports/t0_evaluation_2026-10-31/report.md):

- `fault_v3/research_20260906_final/T0.json`: freeze record (issue time, model hash, protocol)
- `fault_v3/research_20260906_final/forecasts/20260906T185339202028Z.json`: the forecast itself

## Local layout produced by the pipelines

```text
models/
├── experiments/<UTC timestamp>/        # train-v2 runs (regional.joblib, spatial.joblib, comparison.md, ...)
├── fault_v3/
│   ├── research_20260906_final/        # train-v3 run used in the reports (fold_<year>.joblib, fits, calibration)
│   └── legacy_archive/                 # byte-for-byte copy of the legacy models, checked by prepare-v3
├── lstm_model.keras, lstm_scaler.pkl   # legacy LSTM
└── convlstm_*.keras                    # legacy ConvLSTM variants
```

`train-v2` copies the legacy `models/*.keras` files into each experiment and
scores them on the same windows. It therefore needs the legacy LSTM and
ConvLSTM V5 checkpoints (`lstm_model.keras`, `lstm_scaler.pkl`,
`convlstm_v5.keras`). These are not distributed. Rebuild them with the legacy
commands and `src/legacy/models/variants/convlstm_v5.py`, or open an issue to ask for the
original files.
