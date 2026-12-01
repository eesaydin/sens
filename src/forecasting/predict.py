"""Issue a forecast from a frozen v2 run, given an explicit catalog-completeness date."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import GRID, HORIZON, LOOKBACK, build_daily, make_features, schema, validate_catalog
from .evaluation import calibrated


def predict_experiment(run, reference, complete_through, catalog=None):
    run = Path(run)
    ref, coverage = pd.Timestamp(reference), pd.Timestamp(complete_through)
    if ref != ref.normalize() or coverage != coverage.normalize():
        raise ValueError("Use midnight calendar dates in Europe/Istanbul")
    if ref > coverage:
        raise ValueError(
            "Observation coverage ends before the requested forecast; fresh complete data is required"
        )
    if catalog is None:
        catalog = Path(json.loads((run / "manifest.json").read_text())["catalog_path"])
    frame = validate_catalog(pd.read_csv(catalog, low_memory=False))
    # Drop events on or after the reference date before computing anything.
    frame = frame[frame.date < ref]
    if frame.empty or frame.date.min().normalize() > ref - pd.Timedelta(days=LOOKBACK):
        raise ValueError("Insufficient observation history")
    daily = build_daily(frame, end_exclusive=ref + pd.Timedelta(days=1))
    quality = daily["monthly_quality"]
    closed = (quality.month.dt.end_time < ref) & (
        quality.month.dt.end_time >= ref - pd.Timedelta(days=LOOKBACK)
    )
    if quality.loc[closed, "suspect"].any():
        raise ValueError(
            "Observation window overlaps a month flagged for possible catalog incompleteness"
        )
    output = {
        "reference": str(ref.date()),
        "forecast_end_exclusive": str((ref + pd.Timedelta(days=HORIZON)).date()),
        "observed_through_exclusive": str(coverage.date()),
        "last_event": str(frame.date.max()),
        "label": "Experimental forecast scores; not validated earthquake probabilities",
        "models": {},
    }
    with threadpool_limits(limits=2):
        for task in ["regional", "spatial"]:
            bundle = joblib.load(run / f"{task}.joblib")
            if bundle["schema"] != schema():
                raise ValueError("Model/preprocessing schema mismatch")
            if ref < pd.Timestamp(bundle["selected_before"]):
                raise ValueError("Reference date precedes this model's selection cutoff")
            # Spatial background intentionally uses the full supplied past catalog.
            x, names, _, _ = make_features(daily, task)
            if names != bundle["feature_names"]:
                raise ValueError("Feature order does not match the saved model")
            x = x[-1].reshape(-1, len(names))
            p = calibrated(bundle["model"].predict_proba(x)[:, 1], bundle["calibrator"])
            threshold = bundle["threshold"]
            record = {"threshold": threshold, "alert": bool((p >= threshold).any())}
            if task == "regional":
                record["score"] = float(p[0])
            else:
                values = p.reshape(GRID.shape)
                la, lo = GRID.edges
                peaks = np.argsort(-p)[:5]
                record["max_cell_score"] = float(p.max())
                record["alert_cells"] = int((p >= threshold).sum())
                record["top_cells"] = [
                    {
                        "latitude": float((la[i] + la[i + 1]) / 2),
                        "longitude": float((lo[j] + lo[j + 1]) / 2),
                        "score": float(values[i, j]),
                    }
                    for i, j in zip(*np.unravel_index(peaks, GRID.shape))
                ]
            output["models"][task] = record
            del x
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return output
