"""Post-fit diagnostics: GFZ location agreement, kernel normalisation and quiet-period scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad

from .common import ROOT, digest, utc, write_json
from .data import asof_catalog
from .evaluation import scores
from .geometry import xy
from .prepare import load_prepared


def diagnostics(run):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    revisions, gnss, g, meta = load_prepared(manifest["prepared"])
    events = asof_catalog(revisions, meta["coverage_end_exclusive"])
    matches = pd.read_csv(Path(manifest["prepared"]) / "gfz_matches.csv", dtype={"afad_id": str})
    gfz = pd.read_csv(ROOT / "data/raw/fault_v3/gfz.csv", comment="#")
    gfz["gfz_time"] = pd.to_datetime(gfz.origin, format="mixed", utc=True)
    matches["gfz_time"] = pd.to_datetime(matches.gfz_time, format="mixed", utc=True)
    paired = matches.merge(gfz, on="gfz_time").merge(
        events[["event_id", "longitude", "latitude"]],
        left_on="afad_id",
        right_on="event_id",
        suffixes=("_gfz", "_afad"),
    )
    # Keep one-to-one matches only; an AFAD event matched to several GFZ events is dropped.
    paired = paired[~paired.afad_id.duplicated(keep=False)]
    out = {
        "schema": "fault-v3-diagnostics.1",
        "prepared_sha256": digest(Path(manifest["prepared"]) / "manifest.json"),
        "gfz": {
            "one_to_one_matches": len(paired),
            "excluded_repeated_afad_candidates": len(matches) - len(paired),
            "distance_km_quantiles": paired.distance_km.quantile([0.05, 0.5, 0.95]).tolist(),
            "association_scenarios": {},
        },
        "spatial_normalization": {},
    }
    for sigma in [2, 5, 10]:
        a = g.weights(xy(paired.longitude_afad, paired.latitude_afad), sigma)
        b = g.weights(xy(paired.longitude_gfz, paired.latitude_gfz), sigma)
        out["gfz"]["association_scenarios"][str(sigma)] = {
            "mean_total_variation": float(np.abs(a - b).sum(axis=1).mean() / 2),
            "dominant_component_agreement": float(np.mean(a.argmax(axis=1) == b.argmax(axis=1))),
            "interpretation": "same assumed horizontal sigma for both catalogs; GFZ ellipsoid axes are not isotropic measured sigma",
        }
    out["gfz"]["reported_error_axes"] = {
        c: paired[c].quantile([0.05, 0.5, 0.95]).tolist()
        for c in ["min_error", "med_error", "maj_error"]
    }
    out["gfz"][
        "error_axes_interpretation"
    ] = "Published uncertainty axes retained in original catalog units; no horizontal covariance orientation inferred."
    for ratio in [1, 2, 6]:
        # The anisotropic spatial kernel should integrate to one; check it numerically in polar form.
        theta = (np.arange(4096) + 0.5) * 2 * np.pi / 4096
        q = np.cos(theta) ** 2 / ratio + np.sin(theta) ** 2 * ratio
        value = quad(
            lambda r: float(np.mean(2 * r / (1 + r * r * q) ** 2)), 0, np.inf, epsabs=1e-9
        )[0]
        out["spatial_normalization"][str(ratio)] = {
            "integral": value,
            "absolute_error": abs(value - 1),
        }
    df = pd.read_csv(run / "predictions.csv")
    a = df[df.phase.eq("reconstruction") & df.horizon.eq(7)].copy()
    times = pd.to_datetime(a.date, utc=True)
    quiet = np.ones(len(a), bool)
    for date in ["2019-09-26", "2025-04-23"]:
        quiet &= np.abs((times - utc(date)).dt.total_seconds().to_numpy()) > 90 * 86400
    out["quiet_period_scores"] = {
        name: scores(x.observed_count.gt(0), x.p) for name, x in a[quiet].groupby("model")
    }
    chosen = json.loads((run / "results.json").read_text())["selected_candidate"]
    m = a[a.model.eq(chosen)].merge(a[a.model.eq("etas")], on="date", suffixes=("_a", "_b"))
    y = m.observed_count_a.gt(0).to_numpy()
    pa = np.clip(m.p_a, 1e-9, 1 - 1e-9)
    pb = np.clip(m.p_b, 1e-9, 1 - 1e-9)
    gain = float(np.sum(y * np.log(pa / pb) + (1 - y) * np.log((1 - pa) / (1 - pb))))
    count = int(m.observed_count_a.sum())
    out["event_normalized_information_gain"] = {
        "binary_log_score_gain_total": gain,
        "observed_target_events_in_scored_windows": count,
        "nats_per_target_event": gain / count if count else None,
        "definition": "Proper 7-day binary log-score difference divided by observed event count in nonoverlapping scored windows. Not a spatial point-process likelihood.",
    }
    out["analysis_source_hashes"] = {
        str(p.relative_to(ROOT)): digest(p) for p in (ROOT / "src/fault_forecasting").glob("*.py")
    }
    write_json(run / "diagnostics.json", out)
    return out
