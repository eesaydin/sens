"""Offline, read-only application audit. Writes only audit outputs; no retraining.

Run from repository root: .venv/bin/python reports/audit_2026-09-06/run_audit.py
FAIL means an expected correctness property is violated, not an audit runner failure.
Existing model scores reproduce contaminated validation, not independent future skill.
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/sensv2-mpl")
import ast
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src import config as c
from src.legacy.analysis import backtest as bt
from src.legacy.api import kandilli as api
from src.legacy.data import preprocess_grid as pg
from src.legacy.data import preprocess_lstm as pl
from src.legacy.inference import predict_grid as pi
from src.legacy.visualization import heatmap as hm

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
OUT = Path(__file__).resolve().parent
result = {
    "environment": {
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "tensorflow": tf.__version__,
        "sklearn": sklearn.__version__,
    },
    "checks": [],
    "measurements": {},
}


def check(name, good, detail):
    result["checks"].append({"name": name, "status": "PASS" if good else "FAIL", "detail": detail})
    print(result["checks"][-1], flush=True)


def save():
    (OUT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


def metrics(y, p, threshold):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    binary = p >= threshold
    return {
        "samples": len(y),
        "positive_rate": float(y.mean()),
        "threshold": threshold,
        "accuracy": float(np.mean(binary == y)),
        "precision": float(precision_score(y, binary, zero_division=0)),
        "recall": float(recall_score(y, binary, zero_division=0)),
        "f1": float(f1_score(y, binary, zero_division=0)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "confusion_tn_fp_fn_tp": confusion_matrix(y, binary, labels=[0, 1]).ravel().tolist(),
    }


def events(dates, mags, lat=40.5, lon=28.5):
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "magnitude": mags,
            "latitude": lat,
            "longitude": lon,
            "depth": 10.0,
            "location": "test",
        }
    )


class Recorder:
    def predict(self, x, **kwargs):
        self.x = np.array(x)
        return np.zeros((1, *x.shape[2:4], 1), np.float32) if x.ndim == 5 else np.array([[0.1]])


files = [ROOT / "main.py", *sorted((ROOT / "src").rglob("*.py"))]
for f in files:
    ast.parse(f.read_text())
check("python_syntax", True, {"files": len(files)})
df = pd.read_csv(c.MASTER_DATASET_PATH)
df["date"] = pd.to_datetime(df["date"])
check(
    "catalog_integrity",
    not df.isna().any().any()
    and not df.duplicated(["date", "latitude", "longitude", "magnitude"]).any(),
    {"rows": len(df), "start": str(df.date.min()), "end": str(df.date.max())},
)
daily = pl.compute_daily_features(df)
omitted = int((df.date < daily.index.min()).sum())
check(
    "daily_features_preserve_catalog_start",
    daily.index.min() == df.date.min().normalize(),
    {
        "actual_start": str(daily.index.min()),
        "expected_start": str(df.date.min().normalize()),
        "omitted_events": omitted,
    },
)
sample = events(["2025-01-01", "2025-01-02", "2025-01-03"], [4.5, 1.0, 4.2])
out = pl.compute_daily_features(sample)
check(
    "daily_features_preserve_edge_events",
    len(out) == 3 and out.max_mag.max() == 4.5,
    {"dates": [str(x) for x in out.index], "max_magnitude": float(out.max_mag.max())},
)
sample = events(["2025-01-01", "2025-01-02"], [3.0, 4.5])
out = pl.compute_daily_features(sample)
check(
    "daily_features_without_micro_events",
    len(out) == 2 and out.max_mag.max() == 4.5,
    {"days_returned": len(out), "expected_days": 2},
)

Xl = np.load(c.X_LSTM_PATH, mmap_mode="r")
yl = np.load(c.Y_LSTM_PATH, mmap_mode="r")
Xg = np.load(c.X_GRID_PATH, mmap_mode="r")
yg = np.load(c.Y_GRID_PATH, mmap_mode="r")
result["measurements"]["arrays"] = {
    p.name: {"shape": list(a.shape), "dtype": str(a.dtype)}
    for p, a in [(c.X_LSTM_PATH, Xl), (c.Y_LSTM_PATH, yl), (c.X_GRID_PATH, Xg), (c.Y_GRID_PATH, yg)]
}
finite = all(
    np.isfinite(a[i : i + 128]).all() for a in [Xl, yl, Xg, yg] for i in range(0, len(a), 128)
)
check(
    "saved_arrays_finite_and_binary_targets",
    bool(finite and np.isin(yl, [0, 1]).all() and np.isin(yg, [0, 1]).all()),
    {},
)
tr, te = train_test_split(np.arange(len(yl)), test_size=0.2, random_state=42, stratify=yl)
near = [int(np.min(abs(tr - i))) for i in te]
check(
    "lstm_split_has_no_overlapping_windows",
    min(near) >= 30,
    {
        "test_samples": len(te),
        "within_29_days_of_training_fraction": float(np.mean(np.array(near) < 30)),
        "adjacent_training_fraction": float(np.mean(np.array(near) == 1)),
        "saved_adjacent_windows_share_29_days": bool(np.array_equal(Xl[0, 1:], Xl[1, :-1])),
    },
)
latbins = np.arange(c.GRID_MIN_LAT, c.GRID_MAX_LAT + c.GRID_STEP, c.GRID_STEP)
lonbins = np.arange(c.GRID_MIN_LON, c.GRID_MAX_LON + c.GRID_STEP, c.GRID_STEP)
focuslat = np.arange(c.FOCUS_MIN_LAT, c.FOCUS_MAX_LAT + c.FOCUS_GRID_STEP, c.FOCUS_GRID_STEP)
focuslon = np.arange(c.FOCUS_MIN_LON, c.FOCUS_MAX_LON + c.FOCUS_GRID_STEP, c.FOCUS_GRID_STEP)
check(
    "training_and_inference_geography_agree",
    np.array_equal(latbins, focuslat) and np.array_equal(lonbins, focuslon),
    {
        "training_lat_edges": [float(latbins[0]), float(latbins[-1])],
        "inference_lat_edges": [float(focuslat[0]), float(focuslat[-1])],
        "training_lon_edges": [float(lonbins[0]), float(lonbins[-1])],
        "inference_lon_edges": [float(focuslon[0]), float(focuslon[-1])],
        "both_shapes": [len(latbins) - 1, len(lonbins) - 1],
    },
)
first_day = df.date.min().normalize()
counts = np.zeros(Xg[0, ..., 0].shape)
for t in range(30):
    sub = df[
        (df.date >= first_day + pd.Timedelta(days=t))
        & (df.date < first_day + pd.Timedelta(days=t + 1))
    ]
    li = pd.cut(sub.latitude, latbins, labels=False, include_lowest=True)
    lo = pd.cut(sub.longitude, lonbins, labels=False, include_lowest=True)
    for a, b in zip(li, lo):
        if pd.notna(a) and pd.notna(b):
            counts[t, int(a), int(b)] += 1
check(
    "saved_grid_matches_broad_training_geography",
    bool(np.array_equal(counts, Xg[0, ..., 0])),
    {"first_window_days": 30},
)
check(
    "grid_edges_stay_inside_configured_bounds",
    latbins[-1] <= c.GRID_MAX_LAT + 1e-8 and lonbins[-1] <= c.GRID_MAX_LON + 1e-8,
    {"actual_shape": [len(latbins) - 1, len(lonbins) - 1], "intended_shape": [15, 30]},
)

with tempfile.TemporaryDirectory(prefix="sensv2-audit-") as tmp:
    tmp = Path(tmp)
    dates = pd.date_range("2025-01-01", periods=45)
    synthetic = events(dates, [1.0] * 45)
    synthetic.loc[30, "magnitude"] = 4.5
    path = tmp / "catalog.csv"
    synthetic.to_csv(path, index=False)
    with (
        patch.multiple(
            pg, DATA_PROCESSED_DIR=tmp, X_GRID_PATH=tmp / "x.npy", Y_GRID_PATH=tmp / "y.npy"
        ),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        sx, sy = pg.preprocess_grid_dataset(path)
    check(
        "grid_label_includes_first_forecast_day",
        bool(sy[0].max() == 1),
        {
            "input_last_day": str(dates[29]),
            "quake_day": str(dates[30]),
            "actual_target_max": float(sy[0].max()),
        },
    )
    with (
        patch.multiple(
            pl,
            DATA_PROCESSED_DIR=tmp,
            MODELS_DIR=tmp,
            X_LSTM_PATH=tmp / "xl.npy",
            Y_LSTM_PATH=tmp / "yl.npy",
            LSTM_SCALER_PATH=tmp / "s.pkl",
        ),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        sx, sy, scaler = pl.preprocess_lstm_dataset(path)
    check("lstm_label_includes_first_forecast_day", bool(sy[0] == 1), {"first_label": float(sy[0])})

    rec = Recorder()
    boundary = events(["2025-01-01"], [4.5], lat=39.95, lon=28.5)
    with (
        patch.object(pi, "load_model", return_value=rec),
        patch.object(pi, "fetch_date_range_quakes", return_value=boundary),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        pi.run_grid_prediction()
    check(
        "out_of_focus_event_excluded_from_all_channels",
        not rec.x.any(),
        {
            "normalized_count_sum": float(rec.x[..., 0].sum()),
            "normalized_mag_max": float(rec.x[..., 1].max()),
            "event_latitude": 39.95,
        },
    )

    synthetic = events(pd.date_range("2025-01-01", periods=45), [1.0] * 45)
    synthetic.loc[30, "magnitude"] = 4.5
    synthetic.to_csv(path, index=False)
    identity = Mock()
    identity.transform.side_effect = lambda x: x
    regional, spatial = Recorder(), Recorder()
    with (
        patch.object(api, "MASTER_DATASET_PATH", path),
        patch.object(
            bt.joblib if hasattr(bt, "joblib") else __import__("joblib"),
            "load",
            return_value=identity,
        ),
        patch.object(bt, "load_model", side_effect=[regional, spatial]),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        bt.run_forward_validation(pd.Timestamp("2025-01-31").to_pydatetime())
    check(
        "forward_validation_excludes_reference_day_from_lstm_input",
        float(regional.x[..., 3].max()) < 4.5,
        {
            "reference_day_magnitude": 4.5,
            "lstm_input_max_mag": float(regional.x[..., 3].max()),
            "spatial_input_max_mag": float(spatial.x[..., 1].max() * 6.1),
        },
    )

    # Failures and legitimate zero-event days must not be indistinguishable.
    response = Mock(status_code=403)
    session = Mock()
    session.get.return_value = response
    with patch.object(api.requests, "Session", return_value=session):
        failed = api.fetch_daily_quakes("2025-01-01")
    response.status_code = 200
    response.json.return_value = {"status": True, "result": []}
    with patch.object(api.requests, "Session", return_value=session):
        empty = api.fetch_daily_quakes("2025-01-01")
    check(
        "api_outage_distinguishable_from_zero_events",
        failed != empty,
        {"http_403": failed, "empty_day": empty},
    )

    mapped = events(["2025-01-01"], [3.5])
    with (
        patch.object(hm, "fetch_date_range_quakes", return_value=mapped),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        mapfile = hm.generate_heatmap(output_path=tmp / "map.html")
    check("map_with_canonical_schema", Path(mapfile).exists(), {})

model = tf.keras.models.load_model(c.LSTM_MODEL_PATH)
p = model.predict(np.array(Xl[te]), batch_size=64, verbose=0).ravel()
check(
    "saved_lstm_load_and_inference",
    bool(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()),
    {"predictions": len(p)},
)
result["measurements"]["lstm_contaminated_random_split"] = metrics(yl[te], p, 0.6)
result["measurements"]["lstm_always_negative_accuracy"] = float(1 - yl[te].mean())
save()

try:
    tf.keras.models.load_model(c.CONVLSTM_MODEL_PATH, custom_objects={"loss_fn": pi.focal_loss})
    check("fallback_model_loads_with_production_loader", True, {})
except Exception as e:
    check("fallback_model_loads_with_production_loader", False, {"error": str(e)})

v5 = tf.keras.models.load_model(c.CONVLSTM_V5_MODEL_PATH, custom_objects={"loss_fn": pi.focal_loss})
cut = int(len(Xg) * 0.8)
preds = []
persistence = []
for i in range(cut, len(Xg), 16):
    x = np.array(Xg[i : i + 16])
    preds.append(v5(pi.normalize_grid_features(x), training=False).numpy())
    persistence.append((x[:, -7:, :, :, 1].max(axis=1) >= 3.5).astype(float)[..., None])
    if (i - cut) % 160 == 0:
        print("V5 validation progress", i - cut, "/", len(Xg) - cut, flush=True)
p = np.concatenate(preds)
check(
    "saved_v5_load_and_inference",
    bool(np.isfinite(p).all() and p.shape == yg[cut:].shape),
    {"shape": list(p.shape)},
)
result["measurements"]["v5_existing_validation"] = metrics(yg[cut:], p, 0.4)
result["measurements"]["v5_recent_7day_same_cell_persistence"] = metrics(
    yg[cut:], np.concatenate(persistence), 0.5
)
result["measurements"]["v5_always_negative_accuracy"] = float(1 - yg[cut:].mean())
result["measurements"]["v5_training_prevalence_brier"] = float(
    np.mean((yg[cut:] - yg[:cut].mean()) ** 2)
)
result["measurements"][
    "v5_warning"
] = "Validation was used for checkpoint and threshold selection; global normalization also sees it. These are reproduction metrics, not independent future performance. Persistence baseline uses the same stored targets, whose offset is incorrect in current preprocessing."
save()
print("FINAL", json.dumps(result["measurements"], ensure_ascii=False), flush=True)
print(
    "CHECK TOTALS",
    {s: sum(x["status"] == s for x in result["checks"]) for s in ["PASS", "FAIL"]},
    flush=True,
)
