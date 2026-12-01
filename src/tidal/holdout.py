"""Locked confirmatory evaluation on held-out data (2026 onward).

See reports/tidal_holdout/PREREGISTRATION.md. Every analysis choice is in FROZEN; change
nothing here without a dated addendum to the preregistration.

    python -m src.tidal.holdout --cutoff 2026-09-01 [--source data/raw/<new AFAD folder> ...]
    python -m src.tidal.holdout --verify-on-discovery   # mechanics check on 2025, not a test
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.fault_forecasting.common import ROOT, CONTEXT, inside, write_json
from src.fault_forecasting.data import import_afad, asof_catalog, completeness
from src.cleaning.blasts import flag_blasts
from .catalog import MC_PERIODS, assign_faults, zaliapin
from .engine import compute, STUDY_START
from . import stats

FROZEN = {
    "holdout_start": "2026-01-01",
    "a_alt": 0.05,              # alternative modulation (discovery estimate 0.057-0.060, shrunk)
    "phi_pred_deg": -10.0,      # discovery: -9 deg (all), -15 deg (Moon only)
    "e_threshold": 20.0,        # 1/alpha, alpha = 0.05
    "zbz_threshold_log10_eta": -4.566467785311704,  # discovery run with blasts removed
    "blast_p_drop": 0.5,
    "mc_floor": 1.5, "mc_fallback": 2.1,
    "null_mode": "dayshift", "null_k": 1000, "seed": 42,
    "physics": {"moon": True, "sun": True, "friction": 0.4, "component": "coulomb"},
}


def holdout_mc(cat, start):
    """Per-year Mc for years >= start: completeness() estimate, floored at mc_floor."""
    out = {}
    for year in sorted(cat.time.dt.year.unique()):
        if year < pd.Timestamp(start).year:
            continue
        q = completeness(cat[cat.time.dt.year == year].magnitude, minimum=200)
        mc = FROZEN["mc_fallback"] if q["mc"] is None else max(FROZEN["mc_floor"], q["mc"])
        out[int(year)] = {"mc": float(mc), "estimate": q["mc"], "status": q["status"]}
    return out


def load(cutoff, sources, start):
    revisions, _ = import_afad(sources)
    cat = asof_catalog(revisions, cutoff)
    cat = cat[inside(cat, CONTEXT) & cat.time.lt(pd.Timestamp(cutoff, tz="UTC"))].reset_index(drop=True)
    p_blast, blast_info = flag_blasts(cat)
    mcs = holdout_mc(cat, start)
    year = cat.time.dt.year.to_numpy()
    mc = np.full(len(cat), np.inf)
    for y0, y1, m in MC_PERIODS:
        mc[(year >= y0) & (year <= y1) & (year < pd.Timestamp(start).year)] = m
    for y, v in mcs.items():
        mc[year == y] = v["mc"]
    cat["mc"] = mc
    keep = (cat.magnitude.to_numpy() >= mc - 1e-9) & (p_blast < FROZEN["blast_p_drop"])
    cat = cat[keep].sort_values("time").reset_index(drop=True)
    return cat, mcs, blast_info


def evaluate(cutoff, sources=(), start=None, out=None, label="confirmatory"):
    start = start or FROZEN["holdout_start"]
    cutoff_ts = pd.Timestamp(cutoff, tz="UTC")
    cat, mcs, blast_info = load(cutoff, sources, start)
    cat = assign_faults(cat)
    bg, zbz = zaliapin(cat, threshold=FROZEN["zbz_threshold_log10_eta"])
    sel_mask = bg & cat.on_fault.to_numpy() & cat.time.ge(pd.Timestamp(start, tz="UTC")).to_numpy()
    sel = cat[sel_mask].sort_values("time").reset_index(drop=True)
    if len(sel) == 0:
        raise ValueError("No held-out events")
    r = compute(sel, null_k=FROZEN["null_k"], seed=FROZEN["seed"], null_mode=FROZEN["null_mode"],
                study_start=STUDY_START, study_end=cutoff_ts, **FROZEN["physics"])
    ev = stats.e_process(r["phase"], r["null_phase"], FROZEN["a_alt"], FROZEN["phi_pred_deg"])
    centered = stats.centered_null(r["phase"], r["null_phase"])
    times = sel.time[ev.pop("ok_mask")].reset_index(drop=True)
    path = ev.pop("log_e_path")
    monthly = pd.Series(np.exp(path), index=times).groupby(times.dt.strftime("%Y-%m").to_numpy()).last()
    result = {"label": label, "cutoff_exclusive": str(cutoff_ts), "holdout_start": start, "frozen": FROZEN,
              "sources": [str(s) for s in sources], "mc_by_year": mcs, "blast_flags": {k: blast_info[k] for k in
              ("expected_blasts", "probable_blasts_p05")}, "zaliapin": zbz,
              "n_holdout_events": len(sel), "e_process": ev, "e_by_month": monthly.round(4).to_dict(),
              "decision": "evidence threshold reached" if ev["max_e_so_far"] >= FROZEN["e_threshold"] else "not reached",
              "centered_dayshift_estimate": centered,
              "events_needed_for_expected_e20_if_a_equals_a_alt": float(np.log(FROZEN["e_threshold"]) / (FROZEN["a_alt"] ** 2 / 4))}
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "holdout_result.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cutoff", help="exclusive end of data, e.g. 2026-09-01")
    p.add_argument("--source", action="append", default=[], help="extra AFAD raw folder with manifest.json")
    p.add_argument("--out")
    p.add_argument("--verify-on-discovery", action="store_true",
                   help="run the locked pipeline with 2025 as pseudo-holdout (mechanics check only)")
    a = p.parse_args()
    if a.verify_on_discovery:
        r = evaluate("2026-01-01", start="2025-01-01", out=a.out, label="verification on discovery data, not a test")
    else:
        if not a.cutoff:
            p.error("--cutoff is required")
        out = a.out or ROOT / "reports/tidal_holdout" / f"cutoff_{a.cutoff}"
        r = evaluate(a.cutoff, [Path(s) for s in a.source], out=out)
    print(json.dumps({k: r[k] for k in ("label", "n_holdout_events", "e_process", "decision", "centered_dayshift_estimate")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
