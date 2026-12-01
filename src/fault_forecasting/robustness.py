"""Sensitivity checks for a finished run: geometry, location error, context and magnitude type."""

import copy
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.integrate import quad

from .common import inside, utc, write_json
from .data import asof_catalog
from .etas import ETASModel
from .geometry import FaultGeometry, xy
from .models import fit_state, state_multiplier
from .prepare import load_prepared


def robustness(run):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    revisions, gnss, geo, meta = load_prepared(manifest["prepared"])
    events = asof_catalog(revisions, meta["coverage_end_exclusive"])
    models = joblib.load(run / f"fold_{max(manifest['years'])}.joblib")
    base = models["etas"]
    fault = models["fault-etas"]
    result = {}
    p = base.theta
    c = 10 ** p["log10_c"]
    tau = 10 ** p["log10_tau"]
    omega = p["omega"]
    exact = quad(lambda u: np.exp(-u / tau) / (u + c) ** (1 + omega), 0, np.inf, epsabs=1e-8)[0]
    result["temporal_integral_relative_error"] = abs(base.time_integral / exact - 1)
    result["scenarios"] = []
    efsm = json.loads((Path(manifest["prepared"]) / "efsm.json").read_text())
    refs = [
        ("2019-09-01", 2019),
        ("2019-09-27", 2019),
        ("2025-04-01", 2025),
        ("2025-04-24", 2025),
        ("2026-08-01", 2026),
    ]
    for date, year in refs:
        if year not in manifest["years"]:
            continue
        fold = joblib.load(run / f"fold_{year}.joblib")
        b = fold["etas"]
        f = fold["fault-etas"]
        past = events[events.time.lt(utc(date))]
        entry = {"date": date, "experiments": {}}
        for name, model in [
            ("no_fault", b),
            ("fault", f),
            ("state", fold["fault-state"]),
            ("no_gnss", fold["fault-state-no-gnss"]),
        ]:
            sim = model.simulate(
                past, date, n=1024, seed=42, multipliers=state_multiplier(model, past, gnss, date)
            )
            entry["experiments"][name] = {
                "p": (sim["regional_counts"] > 0).mean(axis=0).tolist(),
                "mean_count": sim["regional_counts"].mean(axis=0).tolist(),
            }
        # How the section association changes with mesh size and location error (frozen model).
        for size in [5, 20]:
            g = FaultGeometry(efsm, section_km=size)
            weights = g.weights(xy(past[inside(past)].longitude, past[inside(past)].latitude))
            entry["experiments"][f"mesh_{size}km"] = {
                "n_sections": len(g.ids),
                "association_mass": weights.sum(axis=0).tolist(),
                "kind": "association sensitivity",
            }
        for sigma in [2, 10]:
            weights = geo.weights(
                xy(past[inside(past)].longitude, past[inside(past)].latitude), sigma
            )
            entry["experiments"][f"location_sigma_{sigma}km"] = {
                "association_mass": weights.sum(axis=0).tolist(),
                "kind": "unknown-error scenario, not measured uncertainty",
            }
        for label, size, sigma in [
            ("mesh_5km", 5, 5),
            ("mesh_20km", 20, 5),
            ("location_sigma_2km", 10, 2),
            ("location_sigma_10km", 10, 10),
        ]:
            g = FaultGeometry(efsm, section_km=size)
            g.sigma = sigma
            g.detailed_lines = list(geo.detailed_lines)
            alternative = copy.copy(b)
            alternative.geometry = g
            alternative._make_grid()
            alternative = alternative.with_faults()
            alternative = fit_state(alternative, past, gnss, fold["fit_end"])
            sim = alternative.simulate(
                past,
                date,
                n=1024,
                seed=42,
                multipliers=state_multiplier(alternative, past, gnss, date),
            )
            entry["experiments"][label].update(
                {
                    "p": (sim["regional_counts"] > 0).mean(axis=0).tolist(),
                    "mean_count": sim["regional_counts"].mean(axis=0).tolist(),
                    "fit": "geometry and state refitted before calibration year, shared standard ETAS fit; raw five-date sensitivity, not full ranking",
                    "fault_parameters": alternative.extension_info,
                }
            )
        shifted = copy.copy(f)
        shifted.geometry = FaultGeometry(efsm, shift_km=30)
        shifted._make_grid()
        sim = shifted.simulate(past, date, n=1024, seed=42)
        entry["experiments"]["shifted_geometry_30km"] = {
            "p": (sim["regional_counts"] > 0).mean(axis=0).tolist(),
            "kind": "frozen-model negative control, not refitted",
        }
        # Drop parent events outside the target region; target events are unchanged.
        sim = b.simulate(past[inside(past)], date, n=1024, seed=42)
        entry["experiments"]["without_context_parents"] = {
            "p": (sim["regional_counts"] > 0).mean(axis=0).tolist()
        }
        result["scenarios"].append(entry)
    t = utc("2026-08-01")
    past = events[events.time.lt(t)]
    result["monte_carlo_convergence"] = []
    for count in [256, 1024, 4096]:
        for seed in [42, 173]:
            sim = fault.simulate(past, t, n=count, seed=seed)
            result["monte_carlo_convergence"].append(
                {"n": count, "seed": seed, "p": (sim["regional_counts"] > 0).mean(axis=0).tolist()}
            )
    # Refit on Mw-equivalent magnitudes (Tan 2021 conversions, inside their validity ranges).
    converted = events[events.mw_equivalent.notna()].copy()
    converted["magnitude"] = converted.mw_equivalent
    end = utc(models["fit_end"])
    try:
        converted_model = ETASModel().fit(converted, end, geo, max_iterations=40)
        sim = converted_model.simulate(converted[converted.time.lt(t)], t, n=2048)
        result["mw_equivalent_sensitivity"] = {
            "status": "complete",
            "converted_events": len(converted),
            "fit": converted_model.fit_info,
            "p": (sim["regional_counts"] > 0).mean(axis=0).tolist(),
            "target": "Mw-equivalent >=4; different from primary AFAD reported M target",
        }
    except ValueError as e:
        result["mw_equivalent_sensitivity"] = {"status": "unsupported", "reason": str(e)}
    write_json(run / "robustness.json", result)
    return result
