"""Create a new version with exact v2 feature matching, reusing verified ETAS draws."""

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from .common import ROOT, digest, utc, write_json
from .data import asof_catalog, labels, regional_features
from .experiment import MODEL_NAMES, evaluate
from .integrity import seal, verify
from .models import calibrated, fit_calibration, fit_matched, predict_matched
from .prepare import load_prepared


def refine(source, output):
    source = Path(source)
    out = Path(output)
    verify(source)
    out.mkdir(parents=True, exist_ok=False)
    parent = json.loads((source / "manifest.json").read_text())
    meta = dict(parent)
    meta.update(
        status="running",
        created_at=datetime.now(timezone.utc).isoformat(),
        parent_run=str(source.resolve()),
        parent_manifest_sha256=digest(source / "manifest.json"),
        reuse="Verified ETAS fits, state fits and joint simulation draws reused unchanged; exact original v2 regional feature family and small-HGB settings refitted.",
        source_hashes={
            str(p.relative_to(ROOT)): digest(p)
            for p in (ROOT / "src/fault_forecasting").glob("*.py")
        },
    )
    meta.pop("completed_at", None)
    write_json(out / "manifest.json", meta)
    shutil.copy2(source / "environment.txt", out / "environment.txt")
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in meta["source_hashes"]:
            z.write(ROOT / name, name)
        z.write(ROOT / "configs/fault_v3.json", "configs/fault_v3.json")
    rev, gnss, g, data = load_prepared(meta["prepared"])
    events = asof_catalog(rev, data["coverage_end_exclusive"])
    combined = []
    with threadpool_limits(limits=1):
        for year in meta["years"]:
            models = joblib.load(source / f"fold_{year}.joblib")
            end = utc(models["fit_end"])
            past = events[events.time.lt(end)]
            refs = pd.date_range(utc("2005-01-01"), end - pd.Timedelta(days=30), freq="7D")
            x = regional_features(past, refs)
            for name in ["logistic", "hgb"]:
                models["v2-" + name] = {
                    h: fit_matched(x, (labels(past, refs, h) > 0).astype(int), name)
                    for h in [7, 30]
                }
            frames = []
            for stem in ["calibration", "raw"]:
                f = pd.read_csv(source / f"{stem}_{year}.csv")
                for name in ["v2-logistic", "v2-hgb"]:
                    for h in [7, 30]:
                        mask = f.model.eq(name) & f.horizon.eq(h)
                        x = regional_features(events, pd.to_datetime(f.loc[mask, "date"], utc=True))
                        f.loc[mask, "p_raw"] = predict_matched(models[name][h], x)
                f.to_csv(out / f"{stem}_{year}.csv", index=False)
                shutil.copy2(source / f"{stem}_{year}.json", out / f"{stem}_{year}.json")
                frames.append(f)
            cal, test = frames
            calibrators = {}
            for name in MODEL_NAMES:
                for h in [7, 30]:
                    a = cal[cal.model.eq(name) & cal.horizon.eq(h)]
                    mask = test.model.eq(name) & test.horizon.eq(h)
                    c = fit_calibration(
                        a.p_raw.to_numpy(), a.observed_count.gt(0).astype(int).to_numpy()
                    )
                    calibrators[(name, h)] = c
                    test.loc[mask, "p"] = calibrated(c, test.loc[mask, "p_raw"].to_numpy())
            joblib.dump(models, out / f"fold_{year}.joblib")
            joblib.dump(calibrators, out / f"calibrators_{year}.joblib")
            shutil.copy2(source / f"fit_{year}.json", out / f"fit_{year}.json")
            test["year"] = year
            test["phase"] = "development" if year <= 2017 else "reconstruction"
            combined.append(test)
            print("Matched v2 refit", year, flush=True)
    pd.concat(combined).to_csv(out / "predictions.csv", index=False)
    meta["status"] = "trained"
    meta["completed_at"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "manifest.json", meta)
    evaluate(out)
    seal(out)
    return out
