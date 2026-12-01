"""Run the preregistered stage 1 tidal triggering test.

python -m src.tidal.run [--etas] [--drop-blasts 0.5] [--out reports/tidal_2026-11-25]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.fault_forecasting.common import ROOT, write_json

from . import stats
from .catalog import assign_faults, etas_background, gardner_knopoff, load_events, zaliapin
from .engine import compute, exact_phase_check
from .ephemeris import days_since_j2000, moon_ecliptic, sun_ecliptic

KAF = (265.0, 90.0, 180.0)


def h1(phase, weights=None, null=None, boot=1000):
    res = stats.schuster(phase, weights)
    if boot:
        res.update(stats.bootstrap_cosine(phase, weights, repeats=boot))
    else:
        res["a"], res["phi0_deg"] = stats.fit_cosine(phase, weights)
    if null is not None:
        res["random_time_null"] = stats.null_schuster(null, weights, res["R2"])
    # Smallest modulation detectable at p<0.05 with this many events: R^2 = 3 N -> a = 2 sqrt(3/N).
    res["detectable_a_p05"] = float(2 * np.sqrt(3 / res["n_effective"]))
    res["triggering_direction"] = bool(abs(res["phi0_deg"]) <= 90)
    return res


def run(out, with_etas=False, drop_blasts=None):
    t0 = time.time()
    out = Path(out)
    events = assign_faults(load_events(drop_blasts=drop_blasts))
    bg, zbz = zaliapin(events)
    gk, gk_info = gardner_knopoff(events)
    on = events.on_fault.to_numpy()
    sel = events[on].reset_index(drop=True)
    bg_on, gk_on = bg[on], gk[on]
    mag = sel.magnitude.to_numpy()
    result = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "catalog": {
            "drop_blasts_p_at_least": drop_blasts,
            "events_above_mc": len(events),
            "on_fault": int(on.sum()),
            "primary_background_on_fault": int(bg_on.sum()),
            "zaliapin": zbz,
            "gardner_knopoff": gk_info,
            "fault_counts": sel[bg_on].fault_id.value_counts().to_dict(),
        },
    }

    primary = compute(sel, null_k=1000)
    ph, null = primary["phase"], primary["null_phase"]
    result["grid"] = {
        "cells": primary["cells"],
        "series": primary["series"],
        "exact_vs_grid_phase": exact_phase_check(sel[bg_on].reset_index(drop=True)),
    }

    # Primary H1.
    result["H1"] = h1(ph[bg_on], null=null[bg_on])
    # Secondary hypotheses.
    h2 = stats.one_sided_binomial(
        int(np.sum(primary["stress"][bg_on] > 0)), primary["expected_positive"][bg_on]
    )
    h3 = stats.uniform_mean_test(primary["amplitude_percentile"][bg_on])
    m4 = bg_on & (mag >= 4)
    h4 = h1(ph[m4], null=null[m4], boot=200)
    adjusted = stats.holm({"H2": h2["p"], "H3": h3["p"], "H4": h4["p"]})
    for k, v in (("H2", h2), ("H3", h3), ("H4", h4)):
        v["p_holm"] = adjusted[k]
        result[k] = v

    # Robustness (reported, not decisive).
    rob = {}
    rob["no_declustering"] = h1(ph, boot=200)
    rob["gardner_knopoff"] = h1(ph[gk_on], boot=200)
    plus = mag >= sel.mc.to_numpy() + 0.3 - 1e-9
    sub = sel[plus].reset_index(drop=True)
    bg_plus, _ = zaliapin(sub)
    rob["mc_plus_0.3"] = h1(ph[plus][bg_plus], boot=200)
    for name, kwargs in (
        ("moon_only", {"sun": False}),
        ("shear_only", {"friction": 0.0}),
        ("normal_only", {"component": "normal"}),
    ):
        r = compute(sel, null_k=0, **kwargs)
        rob[name] = h1(r["phase"][bg_on], boot=200)
    all_bg = events[bg].reset_index(drop=True)
    r = compute(all_bg, null_k=0, mechanism=KAF)
    rob["single_mechanism_all_events"] = h1(r["phase"], boot=200)
    years = sel.time.dt.year.to_numpy()
    rob["by_period"] = {
        f"{a}-{b}": h1(ph[bg_on & (years >= a) & (years <= b)], boot=0)
        for a, b, _ in __import__("src.tidal.catalog", fromlist=["MC_PERIODS"]).MC_PERIODS
    }
    if with_etas:
        w, info = etas_background(sel)
        ok = np.isfinite(w)
        rob["etas_weighted"] = {**h1(ph[ok], weights=w[ok], boot=200), "etas": info}
    result["robustness"] = rob

    # Detection-bias diagnostics: solar local time.
    b = sel[bg_on]
    hour = (b.time.dt.hour + b.time.dt.minute / 60 + b.longitude / 15) % 24
    result["diagnostics"] = {
        "solar_24h": stats.schuster(360 * hour / 24),
        "solar_12h": stats.schuster(720 * hour / 24),
        "night_only_H1": h1(ph[bg_on][((hour < 6) | (hour >= 20)).to_numpy()], boot=0),
        "day_only_H1": h1(ph[bg_on][((hour >= 8) & (hour < 18)).to_numpy()], boot=0),
    }

    # Post hoc (added after the first run; not preregistered). The first run showed a strong
    # solar-time pattern concentrated in mining districts, so we (1) recalibrate H1 against
    # Monte Carlo nulls, including one that keeps each event's time of day, (2) drop
    # blast-like cells, (3) use night-time events only.
    hour_all = ((sel.time.dt.hour + sel.time.dt.minute / 60 + sel.longitude / 15) % 24).to_numpy()
    cell = sel.latitude.round(1).astype(str) + "," + sel.longitude.round(1).astype(str)
    day = (hour_all >= 9) & (hour_all < 17)
    share = pd.Series(day).groupby(cell.to_numpy()).agg(["size", "mean"])
    blast_cells = share[(share["size"] >= 10) & (share["mean"] >= 0.7)]
    blast = cell.isin(blast_cells.index).to_numpy()
    night = (hour_all < 6) | (hour_all >= 20)
    shift = compute(sel, null_k=1000, null_mode="dayshift")
    shift_moon = compute(sel, sun=False, null_k=1000, null_mode="dayshift")
    posthoc = {
        "blast_rule": "0.1 deg cells with >=10 events and >=70% between 09-17 local solar time",
        "blast_cells": {
            k: {"events": int(v["size"]), "day_share": float(v["mean"])}
            for k, v in blast_cells.iterrows()
        },
        "blast_events_removed": int((bg_on & blast).sum()),
    }
    sets = {
        "primary": bg_on,
        "no_blast_cells": bg_on & ~blast,
        "night": bg_on & night,
        "night_no_blast_cells": bg_on & night & ~blast,
    }
    for name, m in sets.items():
        posthoc[name] = {
            "n": int(m.sum()),
            "uniform_null": stats.centered_null(ph[m], null[m]),
            "dayshift_null": stats.centered_null(ph[m], shift["null_phase"][m]),
            "moon_only_dayshift_null": stats.centered_null(
                shift_moon["phase"][m], shift_moon["null_phase"][m]
            ),
        }
    result["posthoc"] = posthoc

    # Exploratory: fortnightly (new/full moon) cycle.
    d = days_since_j2000(b.time)
    elong = (moon_ecliptic(d)[0] - sun_ecliptic(d)[0]) % 360
    result["exploratory"] = {"fortnightly_syzygy": stats.schuster(2 * elong)}
    result["runtime_s"] = round(time.time() - t0, 1)

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "results.json", result)
    pd.DataFrame(
        {
            "event_id": sel.event_id,
            "time": sel.time,
            "latitude": sel.latitude,
            "longitude": sel.longitude,
            "magnitude": sel.magnitude,
            "fault_id": sel.fault_id,
            "background_zbz": bg_on,
            "phase_deg": ph,
            "dcfs_pa": primary["stress"],
            "amplitude_percentile": primary["amplitude_percentile"],
        }
    ).to_csv(out / "event_phases.csv.gz", index=False)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "reports/tidal_2026-11-25"))
    p.add_argument("--etas", action="store_true")
    p.add_argument(
        "--drop-blasts",
        type=float,
        default=None,
        help="drop events with blast probability >= this (e.g. 0.5)",
    )
    a = p.parse_args()
    r = run(a.out, a.etas, a.drop_blasts)
    print(
        json.dumps({k: r[k] for k in ("catalog", "H1", "H2", "H3", "H4")}, indent=1, default=str)[
            :4000
        ]
    )


if __name__ == "__main__":
    main()
