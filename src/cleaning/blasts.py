"""Probabilistic quarry/mine blast flagging from time-of-day excess (Wiemer & Baer 2000 idea).

Earthquakes do not follow working hours; blasts do. Around every event we count
neighbours within `radius_km` by local civil hour (Europe/Istanbul) and day type
(Mon-Sat vs Sunday). The natural rate at hour h is the neighbourhood's own night
rate times a global detection factor delta_h (daytime noise lowers detection),
estimated iteratively from neighbourhoods without significant excess. An event at
hour h in a significant neighbourhood gets blast probability
max(0, (observed_h - expected_h) / observed_h).

    python -m src.cleaning.blasts   # writes data/processed/blast_flags/
"""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binom
from src.fault_forecasting.common import ROOT, CONTEXT, inside, write_json
from src.fault_forecasting.geometry import xy

NIGHT_HOURS = [0, 1, 2, 3, 4, 5, 20, 21, 22, 23]
DAY_HOURS = list(range(7, 20))
OUT = ROOT / "data/processed/blast_flags"


def _civil(times):
    local = pd.DatetimeIndex(times).tz_convert("Europe/Istanbul")
    return local.hour.to_numpy(), (local.weekday == 6).astype(int)


def flag_blasts(catalog, radius_km=5.0, alpha=1e-2, min_excess=3, iterations=4, max_magnitude=3.5):
    """Return (P_blast array aligned with catalog, info dict).

    Defaults chosen on non-tidal criteria only (2026-11-25 sweep): residual Mon-Sat noon
    peak vs flagged offshore events (no blasting at sea). 5 km / 1e-2 / 3 removed ~3600
    expected blasts with ~2% offshore; stricter settings left a larger noon peak, looser
    ones doubled offshore flags.

    Counts are distinct (local date, hour) occurrences, not events, so an aftershock
    burst that happens to start in daytime counts once, while a blast schedule
    repeated on many days counts every day. Events with magnitude >= max_magnitude
    are never flagged (quarry and mine blasts in this catalog are small).
    """
    hour, sunday = _civil(catalog.time)
    stratum = sunday * 24 + hour  # 0..47
    day = pd.DatetimeIndex(catalog.time).tz_convert("Europe/Istanbul").normalize().asi8 // (86400 * 10 ** 9)
    key = (day - day.min()) * 48 + stratum
    pts = xy(catalog.longitude.to_numpy(), catalog.latitude.to_numpy())
    tree = cKDTree(pts)
    neighbours = tree.query_ball_point(pts, r=radius_km)
    counts = np.zeros((len(catalog), 48))
    for i, nb in enumerate(neighbours):
        counts[i] = np.bincount(np.unique(key[nb]) % 48, minlength=48)
    # Hours per week in each stratum: Mon-Sat hour = 6 h/week, Sunday hour = 1 h/week.
    exposure = np.r_[np.full(24, 6.0), np.full(24, 1.0)]
    night_idx = np.r_[NIGHT_HOURS, np.array(NIGHT_HOURS) + 24]
    day_idx = np.r_[DAY_HOURS, np.array(DAY_HOURS) + 24]
    night_rate = counts[:, night_idx].sum(1) / exposure[night_idx].sum()  # events per weekly hour

    delta = np.ones(48)
    significant = np.zeros(len(catalog), bool)
    for _ in range(iterations):
        expected = (night_rate + 0.5 / exposure[night_idx].sum())[:, None] * exposure[None, :] * delta[None, :]
        # Conditional test: given day + night occurrences, the day share is binomial under
        # "no blasting", so sampling noise in the night baseline is accounted for.
        day_obs = counts[:, day_idx].sum(1)
        night_obs = counts[:, night_idx].sum(1)
        w_day = float(np.sum(exposure[day_idx] * delta[day_idx]))
        w_night = float(exposure[night_idx].sum())
        p0 = w_day / (w_day + w_night)
        excess = day_obs - night_obs * w_day / w_night
        significant = (binom.sf(day_obs - 1, day_obs + night_obs, p0) < alpha) & (excess >= min_excess)
        clean = ~significant
        # Detection factor per stratum from clean events only, relative to their night rate.
        own = np.bincount(stratum[clean], minlength=48) / exposure
        night_clean = np.bincount(stratum[clean], minlength=48)[night_idx].sum() / exposure[night_idx].sum()
        delta = np.where(np.isin(np.arange(48), night_idx), 1.0, own / night_clean)
    observed = counts[np.arange(len(catalog)), stratum]
    exp_here = expected[np.arange(len(catalog)), stratum]
    in_day = np.isin(stratum, day_idx)
    small = catalog.magnitude.to_numpy() < max_magnitude
    p_blast = np.where(significant & in_day & small,
                       np.clip((observed - exp_here) / np.maximum(observed, 1), 0, 1), 0.0)
    info = {"radius_km": radius_km, "alpha": alpha, "min_excess": min_excess, "max_magnitude": max_magnitude,
            "counting": "distinct local (date, hour) occurrences per neighbourhood",
            "delta_by_hour_monsat": {int(h): float(delta[h]) for h in DAY_HOURS},
            "delta_by_hour_sunday": {int(h): float(delta[24 + h]) for h in DAY_HOURS},
            "significant_neighbourhood_events": int(significant.sum()),
            "expected_blasts": float(p_blast.sum()), "probable_blasts_p05": int((p_blast >= 0.5).sum())}
    return p_blast, info


def hourly_profile(catalog, weights=None):
    hour, sunday = _civil(catalog.time)
    w = np.ones(len(catalog)) if weights is None else np.asarray(weights)
    return {"mon_sat_per_day": (np.bincount(hour[sunday == 0], w[sunday == 0], 24) / 6).round(1).tolist(),
            "sunday": np.bincount(hour[sunday == 1], w[sunday == 1], 24).round(1).tolist()}


def noon_ratio(profile):
    x = np.asarray(profile)
    return float((x[12] + x[13]) / 2 / ((x[9] + x[15] + x[16] + x[10]) / 4))


def build(end="2026-01-01"):
    from src.fault_forecasting.data import import_afad, asof_catalog
    revisions, _ = import_afad()
    cat = asof_catalog(revisions, end)
    cat = cat[inside(cat, CONTEXT)].reset_index(drop=True)
    p, info = flag_blasts(cat)
    keep = 1 - p
    before, after = hourly_profile(cat), hourly_profile(cat, keep)
    hour, sunday = _civil(cat.time)
    likely = p >= 0.5
    # Validation: no blasting at sea, so flagged offshore events estimate false positives.
    sea = cat.location.str.contains("Denizi|Karadeniz", regex=True).to_numpy() if "location" in cat else np.zeros(len(cat), bool)
    info["validation_offshore"] = {"probable_blasts_offshore": int((likely & sea).sum()),
                                   "offshore_share_of_probable": float((likely & sea).mean() / max(likely.mean(), 1e-12)),
                                   "expected_blasts_offshore": float(p[sea].sum()),
                                   "offshore_events": int(sea.sum())}
    areas =(cat[likely].location.str.extract(r"([^\s(]+ \([^)]+\))")[0].fillna(cat[likely].location)
             .value_counts().head(20).to_dict()) if "location" in cat else {}
    info.update({"catalog_events": len(cat), "end": end,
                 "hourly_before": before, "hourly_after_weighted": after,
                 "noon_ratio_mon_sat": {"before": noon_ratio(before["mon_sat_per_day"]),
                                        "after": noon_ratio(after["mon_sat_per_day"])},
                 "probable_blasts_sunday_share": float(sunday[likely].mean()) if likely.any() else None,
                 "probable_blasts_median_magnitude": float(np.median(cat.magnitude[likely])) if likely.any() else None,
                 "probable_blasts_max_magnitude": float(cat.magnitude[likely].max()) if likely.any() else None,
                 "top_locations": areas})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"event_id": cat.event_id, "time": cat.time, "latitude": cat.latitude, "longitude": cat.longitude,
                  "magnitude": cat.magnitude, "p_blast": p.round(4)}).to_csv(OUT / "blast_flags.csv.gz", index=False)
    write_json(OUT / "summary.json", info)
    return cat, p, info


if __name__ == "__main__":
    _, _, info = build()
    print(json.dumps({k: v for k, v in info.items() if not k.startswith("hourly")}, indent=1, ensure_ascii=False))
