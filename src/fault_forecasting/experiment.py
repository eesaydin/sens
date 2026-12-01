"""Yearly rolling-origin training and evaluation of the fault-aware ETAS models."""

import json
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .common import ROOT, digest, inside, utc, write_json
from .data import asof_catalog, covered, labels, regional_features
from .etas import ETASModel
from .evaluation import consistency, paired_interval, reliability, scores
from .geometry import xy
from .models import (
    calibrated,
    fit_calibration,
    fit_matched,
    fit_state,
    predict_matched,
    state_multiplier,
)
from .prepare import load_prepared

MODEL_NAMES = [
    "rate",
    "v2-logistic",
    "v2-hgb",
    "etas",
    "fault-etas",
    "fault-state",
    "fault-state-no-gnss",
]


def dates_for(year, end):
    start = utc(f"{year}-01-01")
    stop = min(utc(f"{year+1}-01-01"), utc(end)) - pd.Timedelta(days=30)
    return (
        pd.date_range(start, stop, freq="7D") if stop >= start else pd.DatetimeIndex([], tz="UTC")
    )


def fit_fold(events, gnss, geometry, year, folder, max_iterations):
    path = folder / f"fold_{year}.joblib"
    if path.exists():
        return joblib.load(path)
    end = utc(f"{year-1}-01-01")
    past = events[events.time.lt(end)]
    print(f"Fit {year}: training before {end.date()}", flush=True)
    base = ETASModel().fit(past, end, geometry, max_iterations=max_iterations)
    fault = base.with_faults()
    models = {
        "etas": base,
        "fault-etas": fault,
        "fault-state": fit_state(fault, past, gnss, end),
        "fault-state-no-gnss": fit_state(fault, past, gnss, end, use_gnss=False),
    }
    refs = pd.date_range(utc("2005-01-01"), end - pd.Timedelta(days=30), freq="7D")
    x = regional_features(past, refs)
    for name in ["logistic", "hgb"]:
        models["v2-" + name] = {
            h: fit_matched(x, (labels(past, refs, h) > 0).astype(int), name) for h in [7, 30]
        }
    models["fit_end"] = str(end)
    models["year"] = year
    joblib.dump(models, path)
    write_json(
        folder / f"fit_{year}.json",
        {
            "etas": base.fit_info,
            "fault": fault.extension_info,
            "state": models["fault-state"].state_fit_info,
        },
    )
    return models


def predict_rows(models, events, gnss, dates, n_simulations, geometry, cache=None):
    rows = []
    diagnostics = []
    if cache is not None and cache.exists():
        return pd.read_csv(cache), json.loads(cache.with_suffix(".json").read_text())
    x = regional_features(events, dates)
    machine = {
        name: {h: predict_matched(models[name][h], x) for h in [7, 30]}
        for name in ["v2-logistic", "v2-hgb"]
    }
    for k, t in enumerate(dates):
        past = events[events.time.lt(t)]
        obs = events[inside(events) & events.time.ge(t) & events.time.lt(t + pd.Timedelta(days=30))]
        y = {h: int(labels(events, [t], h)[0]) for h in [7, 30]}
        local = past[inside(past) & past.time.ge(t - pd.Timedelta(days=365))]
        rate = (local.magnitude.ge(4).sum() + 0.5) / 365
        for name in ["rate", "v2-logistic", "v2-hgb"]:
            for h in [7, 30]:
                p = 1 - np.exp(-rate * h) if name == "rate" else machine[name][h][k]
                rows.append(
                    {
                        "date": str(t),
                        "horizon": h,
                        "model": name,
                        "observed_count": y[h],
                        "p_raw": float(p),
                        "expected_count": float(rate * h) if name == "rate" else None,
                    }
                )
        for name in ["etas", "fault-etas", "fault-state", "fault-state-no-gnss"]:
            model = models[name]
            multipliers = state_multiplier(model, past, gnss, t)
            sim = model.simulate(
                past,
                t,
                n=n_simulations,
                seed=42 + int(t.value // 86400_000_000_000),
                multipliers=multipliers,
            )
            for j, h in enumerate([7, 30]):
                counts = sim["regional_counts"][:, j]
                success = int((counts > 0).sum())
                rows.append(
                    {
                        "date": str(t),
                        "horizon": h,
                        "model": name,
                        "observed_count": y[h],
                        "p_raw": success / n_simulations,
                        "expected_count": float(counts.mean()),
                        "mc_standard_error": float(
                            np.sqrt(
                                (success + 0.5)
                                / (n_simulations + 1)
                                * (1 - (success + 0.5) / (n_simulations + 1))
                                / (n_simulations + 1)
                            )
                        ),
                    }
                )
            oo = obs[obs.magnitude.ge(model.mc)]
            observed_space = model.geometry.weights(xy(oo.longitude, oo.latitude)).sum(axis=0)
            observed_mag = np.bincount(
                np.clip(np.floor(oo.magnitude.to_numpy() - model.mc).astype(int), 0, 3), minlength=4
            )
            diagnostics.append(
                {
                    "date": str(t),
                    "model": name,
                    **consistency(sim, len(oo), observed_space, observed_mag),
                }
            )
        if k % 20 == 0:
            print(f"Forecast {t.date()} ({k+1}/{len(dates)})", flush=True)
    result = pd.DataFrame(rows)
    if cache is not None:
        result.to_csv(cache, index=False)
        write_json(cache.with_suffix(".json"), diagnostics)
    return result, diagnostics


def train(prepared=None, output=None, simulations=None, years=None):
    prepared = Path(prepared or ROOT / "data/processed/fault_v3_utc")
    out = Path(
        output or ROOT / "models/fault_v3" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    protocol = json.loads((ROOT / "configs/fault_v3.json").read_text())
    if simulations is not None:
        protocol["simulation_count"] = simulations
    requested = years or protocol["development"] + protocol["evaluation_years"]
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    fingerprint = {
        str(p.relative_to(ROOT)): digest(p) for p in (ROOT / "src/fault_forecasting").glob("*.py")
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_hashes"] != fingerprint:
            raise ValueError("Code changed; use a new experiment directory")
        if manifest["protocol"] != protocol or manifest["years"] != requested:
            raise ValueError("Resume protocol mismatch")
    else:
        manifest = {
            "schema": "fault-v3.0",
            "status": "running",
            "prepared": str(prepared.resolve()),
            "prepared_sha256": digest(prepared / "manifest.json"),
            "source_hashes": fingerprint,
            "protocol": protocol,
            "years": requested,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "availability": "retrospective reconstruction; all evaluation periods used for research",
            "promote": False,
            "python": platform.python_version(),
        }
        write_json(manifest_path, manifest)
        with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name in fingerprint:
                z.write(ROOT / name, name)
            z.write(ROOT / "configs/fault_v3.json", "configs/fault_v3.json")
        (out / "environment.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        )
    revisions, gnss, geometry, meta = load_prepared(prepared)
    events = asof_catalog(revisions, meta["coverage_end_exclusive"])
    coverage = json.loads((prepared / "coverage.json").read_text())
    combined = []
    try:
        with threadpool_limits(limits=1):
            for year in requested:
                models = fit_fold(
                    events, gnss, geometry, year, out, protocol["limits"]["em_iterations"]
                )
                caldates = dates_for(year - 1, f"{year}-01-01")
                testdates = dates_for(year, meta["coverage_end_exclusive"])
                for dates in [caldates, testdates]:
                    if not all(
                        covered(coverage, t - pd.Timedelta(days=365), t + pd.Timedelta(days=30))
                        for t in dates
                    ):
                        raise ValueError("Coverage gap in evaluation")
                cal, _ = predict_rows(
                    models,
                    events,
                    gnss,
                    caldates,
                    protocol["simulation_count"],
                    geometry,
                    out / f"calibration_{year}.csv",
                )
                test, _ = predict_rows(
                    models,
                    events,
                    gnss,
                    testdates,
                    protocol["simulation_count"],
                    geometry,
                    out / f"raw_{year}.csv",
                )
                calibrators = {}
                for name in MODEL_NAMES:
                    for h in [7, 30]:
                        a = cal[(cal.model == name) & (cal.horizon == h)]
                        idx = (test.model == name) & (test.horizon == h)
                        # Sigmoid calibration fitted on the previous year only.
                        c = fit_calibration(
                            a.p_raw.to_numpy(), a.observed_count.gt(0).astype(int).to_numpy()
                        )
                        calibrators[(name, h)] = c
                        test.loc[idx, "p"] = calibrated(c, test.loc[idx, "p_raw"].to_numpy())
                joblib.dump(calibrators, out / f"calibrators_{year}.joblib")
                test["year"] = year
                test["phase"] = "development" if year <= 2017 else "reconstruction"
                combined.append(test)
                pd.concat(combined).to_csv(out / "predictions.csv", index=False)
                print(f"Completed fold {year}", flush=True)
        manifest["status"] = "trained"
        manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        evaluate(out)
        from .integrity import seal

        seal(out)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        write_json(manifest_path, manifest)
        raise
    return out


def evaluate(run):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    df = pd.read_csv(run / "predictions.csv")
    dev = df[(df.phase == "development") & df.horizon.eq(7)]
    if not dev.empty:
        ranking = {
            name: scores(a.observed_count.gt(0).astype(int), a.p)["brier"]
            for name, a in dev.groupby("model")
        }
        v2 = min(["v2-logistic", "v2-hgb"], key=lambda n: ranking[n])
        chosen = min(["fault-etas", "fault-state"], key=lambda n: ranking[n])
    else:
        ranking = {}
        v2 = "v2-logistic"
        chosen = "fault-etas"
    test = df[df.phase == "reconstruction"]
    results = {
        "development_ranking": ranking,
        "v2_matched": v2,
        "selected_candidate": chosen,
        "metrics": {},
        "yearly": {},
        "comparisons": {},
        "reliability": {},
        "sequence_analysis": {},
        "promotion": {"promote": False},
    }
    for h in [7, 30]:
        results["metrics"][str(h)] = {}
        results["reliability"][str(h)] = {}
        for name, a in test[test.horizon == h].groupby("model"):
            y = a.observed_count.gt(0).astype(int).to_numpy()
            p = a.p.to_numpy()
            results["metrics"][str(h)][name] = scores(y, p)
            results["metrics"][str(h)][name]["raw_brier"] = scores(y, a.p_raw.to_numpy())["brier"]
            results["reliability"][str(h)][name] = reliability(y, p)
        for year, a in test[test.horizon == h].groupby("year"):
            results["yearly"][f"{year}/{h}"] = {
                name: scores(b.observed_count.gt(0).astype(int), b.p)
                for name, b in a.groupby("model")
            }
    primary = test[test.horizon == 7]
    for comparator in ["etas", v2, "rate", "fault-state-no-gnss"]:
        a = primary[primary.model == chosen]
        b = primary[primary.model == comparator]
        m = a.merge(b, on=["date", "horizon"], suffixes=("_a", "_b"))
        if len(m):
            results["comparisons"][comparator] = {
                str(block): paired_interval(
                    m.date, m.observed_count_a.gt(0).astype(int), m.p_a, m.p_b, block_days=block
                )
                for block in [90, 30, 180]
            }
    # Scores in the 90 days before and after the 2019 and 2025 mainshocks.
    times = pd.to_datetime(test.date, utc=True)
    for label, t in [("2019", utc("2019-09-26")), ("2025", utc("2025-04-23"))]:
        for phase, mask in [
            ("before", (times >= t - pd.Timedelta(days=90)) & (times < t)),
            ("after", (times >= t) & (times < t + pd.Timedelta(days=90))),
        ]:
            subset = test[mask & test.horizon.eq(7)]
            results["sequence_analysis"][label + "_" + phase] = {
                name: scores(a.observed_count.gt(0).astype(int), a.p)
                for name, a in subset.groupby("model")
            }
    evidence = bool(ranking) and len(primary) > 0
    fit_records = [json.loads(p.read_text())["etas"] for p in run.glob("fit_*.json")]
    eligibility = {
        "all_requested_years": set(range(2015, 2027)).issubset(manifest["years"]),
        "all_fits_converged": bool(fit_records) and all(f["converged"] for f in fit_records),
        "subcritical_fits": bool(fit_records)
        and all(0 <= f["branching_ratio"] < 1 for f in fit_records),
    }
    eligibility["past_completeness_supported"] = all(
        not joblib.load(run / f"fold_{year}.joblib")["etas"].quality.get("fallback", True)
        for year in manifest["years"]
    )
    evidence &= all(eligibility.values())
    for comparator in ["etas", v2]:
        interval = results["comparisons"].get(comparator, {}).get("90", {}).get("interval")
        evidence &= interval is not None and interval[1] < 0
        a = primary[(primary.model == chosen) & primary.year.ne(2025)]
        b = primary[(primary.model == comparator) & primary.year.ne(2025)]
        m = a.merge(b, on=["date", "horizon"], suffixes=("_a", "_b"))
        if len(m):
            ci = paired_interval(m.date, m.observed_count_a.gt(0).astype(int), m.p_a, m.p_b)
            results["comparisons"][comparator]["excluding_2025"] = ci
            evidence &= ci["interval"][1] < 0
        else:
            evidence = False
    results["promotion"] = {
        "promote": False,
        "retrospective_superiority": bool(evidence),
        "verdict": (
            "Geçmiş yeniden değerlendirmede üstünlük; ileriye dönük doğrulama gerekli"
            if evidence
            else "Üstünlük gösterilemedi"
        ),
        "prospective_validation": "pending; no automatic promotion",
        "simulation_count": manifest["protocol"]["simulation_count"],
    }
    results["promotion"]["eligibility"] = eligibility
    results["promotion"][
        "monte_carlo_caveat"
    ] = "Paired intervals are conditional on sampled forecasts; consult higher-count convergence before claiming a small gain."
    # Binary log-score gain over ETAS; this is not a point-process likelihood.
    results["information_gain"] = {
        "status": "reported below as proper binary log-score gain; not point-process event likelihood",
        "vs_etas": {
            str(h): results["metrics"][str(h)].get("etas", {}).get("log_loss", np.nan)
            - results["metrics"][str(h)].get(chosen, {}).get("log_loss", np.nan)
            for h in [7, 30]
        },
    }
    write_json(run / "results.json", results)
    return results
