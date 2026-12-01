"""Original LSTM / ConvLSTM research line (September 2025 – September 2026).

Kept for reproducibility and comparison only. The 2026-09-06 audit
(``reports/audit_2026-09-06/report.md``) found target leakage, random
train/test splits on overlapping windows and a training/inference grid
mismatch in this code. Do not use it for new work; see ``src.forecasting``,
``src.fault_forecasting`` and ``src.tidal`` instead.
"""
