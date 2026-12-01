"""Catalog selection, EFSM fault assignment and declustering for the tidal test."""
import json
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from sklearn.mixture import GaussianMixture
from src.fault_forecasting.common import ROOT, CONTEXT, inside
from src.fault_forecasting.data import import_afad, asof_catalog
from src.fault_forecasting.geometry import xy, project

# Frozen in PREREGISTRATION.md: (first year, last year inclusive, Mc).
MC_PERIODS = [(2004, 2007, 2.8), (2008, 2012, 3.1), (2013, 2017, 2.5), (2018, 2021, 1.5), (2022, 2025, 2.1)]
EFSM_PATH = ROOT / "data/raw/fault_v3/efsm.json"
END = pd.Timestamp("2026-01-01", tz="UTC")


BLAST_FLAGS = ROOT / "data/processed/blast_flags/blast_flags.csv.gz"


def load_events(mc_offset=0.0, drop_blasts=None):
    """Catalog above period Mc. drop_blasts: remove events with p_blast >= this value
    (flags from src.cleaning.blasts) before any further step, declustering included."""
    revisions, _ = import_afad()
    cat = asof_catalog(revisions, END)
    cat = cat[inside(cat, CONTEXT) & cat.time.lt(END)].copy()
    if drop_blasts is not None:
        flags = pd.read_csv(BLAST_FLAGS, dtype={"event_id": str}).set_index("event_id").p_blast
        p = cat.event_id.map(flags)
        if p.isna().any():
            raise ValueError("Blast flags missing for %d events; rebuild with python -m src.cleaning.blasts" % p.isna().sum())
        cat = cat[p.to_numpy() < drop_blasts].copy()
    year = cat.time.dt.year
    mc = np.full(len(cat), np.inf)
    for y0, y1, m in MC_PERIODS:
        mc[(year >= y0).to_numpy() & (year <= y1).to_numpy()] = m + mc_offset
    cat["mc"] = mc
    cat = cat[cat.magnitude.to_numpy() >= cat.mc.to_numpy() - 1e-9]
    return cat.sort_values("time").reset_index(drop=True)


def assign_faults(events, max_km=20.0):
    """Nearest EFSM20 composite-fault top trace within max_km; strike/dip/rake averages."""
    features = json.loads(EFSM_PATH.read_text())["features"]
    lines = [project(shape(f["geometry"])) for f in features]
    tree = shapely.STRtree(lines)
    pts = shapely.points(xy(events.longitude.to_numpy(), events.latitude.to_numpy()))
    (src, dst), dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
    out = events.copy()
    out["fault_id"] = None
    out["fault_km"] = np.nan
    for col in ("strike", "dip", "rake"):
        out[col] = np.nan
    out.loc[src, "fault_km"] = dist
    props = [features[i]["properties"] for i in dst]
    out.loc[src, "fault_id"] = [p["idfs"] for p in props]
    out.loc[src, "strike"] = [float(p["strikeavg"]) for p in props]
    out.loc[src, "dip"] = [float(p["dipavg"]) for p in props]
    out.loc[src, "rake"] = [float(p["rakeavg"]) for p in props]
    out["on_fault"] = out.fault_km.le(max_km)
    return out


def _years(times):
    return (times - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds().to_numpy() / (365.25 * 86400)


def zaliapin(events, b=1.0, df=1.6, q=0.5, min_km=0.1, chunk=2000, threshold=None):
    """Zaliapin & Ben-Zion (2013) nearest-neighbour proximity; True = background (mainshock).

    threshold: fixed log10 eta cut (e.g. frozen from the discovery run); fitted by a
    two-component Gaussian mixture when None."""
    t = _years(events.time)
    p = xy(events.longitude.to_numpy(), events.latitude.to_numpy())
    m = events.magnitude.to_numpy()
    n = len(events)
    log_eta = np.full(n, np.nan)
    for a in range(1, n, chunk):
        j = np.arange(a, min(n, a + chunk))
        dt = t[j][:, None] - t[None, :j[-1] + 1]
        r = np.hypot(p[j, 0][:, None] - p[None, :j[-1] + 1, 0], p[j, 1][:, None] - p[None, :j[-1] + 1, 1])
        valid = dt > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            le = np.log10(dt) + df * np.log10(np.maximum(r, min_km)) - b * m[None, :j[-1] + 1]
        le[~valid] = np.inf
        log_eta[j] = le.min(axis=1)
    finite = np.isfinite(log_eta)
    lo = hi = None
    if threshold is None:
        gm = GaussianMixture(2, random_state=42).fit(log_eta[finite, None])
        lo, hi = np.sort(gm.means_.ravel())
        grid = np.linspace(lo, hi, 2001)
        post = gm.predict_proba(grid[:, None])[:, np.argmax(gm.means_.ravel())]
        threshold = float(grid[np.argmin(np.abs(post - 0.5))])
    background = ~finite | (log_eta > threshold)
    return background, {"threshold_log10_eta": threshold, "cluster_means": None if lo is None else [float(lo), float(hi)],
                        "background_fraction": float(background.mean())}


def gardner_knopoff(events):
    """Gardner & Knopoff (1974) windows; True = background. Events after a larger shock are removed."""
    t = events.time.to_numpy()
    p = xy(events.longitude.to_numpy(), events.latitude.to_numpy())
    m = events.magnitude.to_numpy()
    keep = np.ones(len(events), bool)
    for i in np.argsort(-m, kind="stable"):
        if not keep[i]:
            continue
        L = 10 ** (0.1238 * m[i] + 0.983)
        T = 10 ** (0.032 * m[i] + 2.7389) if m[i] >= 6.5 else 10 ** (0.5409 * m[i] - 0.547)
        w = (t > t[i]) & (t <= t[i] + np.timedelta64(int(T * 86400), "s")) & keep
        idx = np.where(w)[0]
        if idx.size:
            r = np.hypot(p[idx, 0] - p[i, 0], p[idx, 1] - p[i, 1])
            keep[idx[(r <= L) & (m[idx] <= m[i])]] = False
    return keep, {"background_fraction": float(keep.mean())}


def etas_background(events):
    """Background probabilities from the project's pinned ETAS fit (its own Mc >= 3 floor)."""
    from src.fault_forecasting.etas import ETASModel
    from src.fault_forecasting.prepare import load_prepared
    revisions, _, geometry, _ = load_prepared(ROOT / "data/processed/fault_v3_20260906_final")
    full = asof_catalog(revisions, END)
    model = ETASModel().fit(full, END, geometry)
    bg = model.background_events.P_background
    weights = events.event_id.astype(str).map(bg).to_numpy(dtype=float)
    return weights, {"etas_mc": model.mc, "branching_ratio": model.branching_ratio,
                     "matched": int(np.isfinite(weights).sum())}
