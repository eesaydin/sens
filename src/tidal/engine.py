"""Tidal Coulomb stress phase for catalog events and Monte Carlo random-time nulls.

Stress is evaluated on a 0.5 deg cell grid at 5-minute steps for the whole study
span; each event uses its cell and fault-mechanism series. Per series we keep the
Tanaka phase, the fraction of time with positive stress and each UTC day's maximum
|stress| (for the amplitude test).
"""
import numpy as np
import pandas as pd
from .ephemeris import bodies, days_since_j2000
from .stress import surface_stress, coulomb, resolve
from .phase import phase_series

CELL = 0.5
STEP_MIN = 5
SERIES_START = pd.Timestamp("2003-12-31", tz="UTC")
SERIES_END = pd.Timestamp("2026-01-02", tz="UTC")
STUDY_START = pd.Timestamp("2004-01-01", tz="UTC")
STUDY_END = pd.Timestamp("2026-01-01", tz="UTC")
PER_DAY = 24 * 60 // STEP_MIN


def cell_center(x):
    return np.floor(np.asarray(x) / CELL) * CELL + CELL / 2


def _stress_component(s, strike, dip, rake, friction, component):
    if component == "coulomb":
        return coulomb(*s, strike, dip, rake, friction=friction)
    shear, normal = resolve(*s, strike, dip, rake)
    return shear if component == "shear" else normal


def compute(events, moon=True, sun=True, friction=0.4, component="coulomb", null_k=1000, seed=42,
            mechanism=None, null_mode="uniform", study_start=STUDY_START, study_end=STUDY_END):
    """Per-event tidal phase and diagnostics.

    events needs latitude, longitude, time and (unless mechanism is given) strike, dip, rake.
    Returns dict of arrays aligned with events plus 'null_phase' [n, null_k].
    null_mode 'uniform' draws random times over the study span; 'dayshift' moves each
    event by a random whole number of days (|k| >= 1), which keeps its time of day and so
    any solar-time detection or blasting pattern, while scrambling lunar phase.
    """
    step = STEP_MIN / 1440.0
    d0 = days_since_j2000([SERIES_START])[0]
    series_end = max(SERIES_END, pd.Timestamp(study_end).normalize() + pd.Timedelta(days=1))
    d = d0 + step * np.arange(int(round((days_since_j2000([series_end])[0] - d0) / step)))
    body_list = bodies(d, moon=moon, sun=sun)
    lo = int(round((days_since_j2000([study_start])[0] - d0) / step))
    hi = int(round((days_since_j2000([study_end])[0] - d0) / step))
    day_lo, day_hi = lo // PER_DAY, hi // PER_DAY

    n = len(events)
    idx = np.rint((days_since_j2000(events.time) - d0) / step).astype(np.int64)
    rng = np.random.default_rng(seed)
    null_idx = None
    if null_k and null_mode == "uniform":
        null_idx = rng.integers(lo, hi, size=(n, null_k))
    elif null_k and null_mode == "dayshift":
        kmin = np.ceil((lo - idx) / PER_DAY).astype(np.int64)
        kmax = np.floor((hi - 1 - idx) / PER_DAY).astype(np.int64)
        k = rng.integers(kmin[:, None], kmax[:, None] + 1, size=(n, null_k))
        k[k == 0] = np.where(kmax[:, None] >= 1, 1, -1).repeat(null_k, 1)[k == 0]
        null_idx = idx[:, None] + k * PER_DAY
    elif null_k:
        raise ValueError("Unknown null_mode " + null_mode)

    mech = events[["strike", "dip", "rake"]].to_numpy(float) if mechanism is None else \
        np.tile(np.asarray(mechanism, float), (n, 1))
    keys = pd.DataFrame({"clat": cell_center(events.latitude), "clon": cell_center(events.longitude),
                         "strike": mech[:, 0], "dip": mech[:, 1], "rake": mech[:, 2]})
    out = {k: np.full(n, np.nan) for k in ("phase", "stress", "expected_positive", "amplitude_percentile")}
    out["null_phase"] = np.full((n, null_k), np.nan, dtype=np.float32) if null_k else None
    groups = keys.groupby(["clat", "clon"], sort=False)
    for (clat, clon), cell_rows in groups:
        s = surface_stress(clat, clon, None, body_list=body_list)
        for (strike, dip, rake), rows in cell_rows.groupby(["strike", "dip", "rake"], sort=False):
            r = rows.index.to_numpy()
            series = _stress_component(s, strike, dip, rake, friction, component)
            phase = phase_series(series)
            out["phase"][r] = phase[idx[r]]
            out["stress"][r] = series[idx[r]]
            out["expected_positive"][r] = float(np.mean(series[lo:hi] > 0))
            daily = np.abs(series[: (len(series) // PER_DAY) * PER_DAY]).reshape(-1, PER_DAY).max(axis=1)
            ref = np.sort(daily[day_lo:day_hi])
            out["amplitude_percentile"][r] = np.searchsorted(ref, daily[idx[r] // PER_DAY]) / len(ref)
            if null_k:
                out["null_phase"][r] = phase[null_idx[r]]
    out["cells"] = int(groups.ngroups)
    out["series"] = int(keys.drop_duplicates().shape[0])
    return out


def exact_phase_check(events, sample=500, seed=7, moon=True, sun=True, friction=0.4):
    """Phase difference between exact event coordinates and the cell-centre grid."""
    rng = np.random.default_rng(seed)
    pick = events.iloc[rng.choice(len(events), min(sample, len(events)), replace=False)].reset_index(drop=True)
    grid = compute(pick, moon=moon, sun=sun, friction=friction, null_k=0)["phase"]
    step = STEP_MIN / 1440.0
    diffs = []
    for i, ev in pick.iterrows():
        dc = days_since_j2000([ev.time])[0]
        # Align samples with the grid's 5-minute lattice so only location differs.
        d0 = days_since_j2000([SERIES_START])[0]
        k = np.rint((dc - d0) / step)
        d = d0 + step * (k + np.arange(-288, 289))
        s = surface_stress(ev.latitude, ev.longitude, d, moon=moon, sun=sun)
        ph = phase_series(coulomb(*s, ev.strike, ev.dip, ev.rake, friction=friction))[288]
        diffs.append((ph - grid[i] + 180) % 360 - 180)
    diffs = np.abs(np.asarray(diffs))
    diffs = diffs[np.isfinite(diffs)]
    return {"n": int(len(diffs)), "median_abs_deg": float(np.median(diffs)),
            "p95_abs_deg": float(np.quantile(diffs, .95)), "max_abs_deg": float(diffs.max())}
