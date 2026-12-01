"""One calendar, spatial grid and [reference, reference + 7 days) target contract."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..legacy.data.merger import standardize_columns

SCHEMA_VERSION = "causal-v2.1"
LOOKBACK = 90
HORIZON = 7


@dataclass(frozen=True)
class Grid:
    min_lat: float = 39.0
    max_lat: float = 42.0
    min_lon: float = 26.0
    # Whole 0.2° cells only, up to the catalog's eastern edge at 31.5°E.
    max_lon: float = 31.4
    step: float = 0.2

    @property
    def shape(self):
        return (
            round((self.max_lat - self.min_lat) / self.step),
            round((self.max_lon - self.min_lon) / self.step),
        )

    @property
    def edges(self):
        h, w = self.shape
        return (
            np.linspace(self.min_lat, self.max_lat, h + 1),
            np.linspace(self.min_lon, self.max_lon, w + 1),
        )

    def indices(self, lat, lon):
        a, b = self.edges
        lat, lon = np.asarray(lat), np.asarray(lon)
        valid = (
            (lat >= self.min_lat)
            & (lat < self.max_lat)
            & (lon >= self.min_lon)
            & (lon < self.max_lon)
        )
        return (
            np.searchsorted(a, lat, side="right") - 1,
            np.searchsorted(b, lon, side="right") - 1,
            valid,
        )


GRID = Grid()


def validate_catalog(frame):
    frame = standardize_columns(frame.copy())
    required = ["date", "latitude", "longitude", "magnitude", "depth"]
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"Missing catalog fields: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise", format="mixed")
    if frame.date.dt.tz is not None:
        frame["date"] = frame.date.dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)
    for col in required[1:]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if frame[required].isna().any().any() or not np.isfinite(frame[required[1:]].values).all():
        raise ValueError("Catalog contains missing or non-finite values")
    # Small negative depths can reflect the vertical reference, not corrupt events.
    if not frame.magnitude.between(-3, 10).all() or not frame.depth.between(-5, 800).all():
        raise ValueError("Catalog contains invalid magnitude or depth")
    frame = frame[
        (frame.latitude >= 39)
        & (frame.latitude <= 42)
        & (frame.longitude >= 25)
        & (frame.longitude <= 31.5)
    ]
    return (
        frame.drop_duplicates(["date", "latitude", "longitude", "magnitude"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def rolling_past(x, window, maximum=False):
    """At index t, aggregate x[t-window:t]; x[t] is never included."""
    shape = x.shape
    flat = np.asarray(x).reshape(len(x), -1)
    if maximum:
        out = pd.DataFrame(flat).rolling(window, min_periods=1).max().shift(1).fillna(0).values
    else:
        sums = np.vstack([np.zeros((1, flat.shape[1])), np.cumsum(flat, axis=0, dtype=np.float64)])
        i = np.arange(len(x))
        out = sums[i] - sums[np.maximum(i - window, 0)]
    return out.reshape(shape).astype(np.float32)


def forward_targets(mag, threshold):
    """Only complete 7-day targets; trailing unknown labels stay -1."""
    out = np.full(mag.shape, -1, dtype=np.int8)
    if len(mag) >= HORIZON:
        out[: len(mag) - HORIZON + 1] = (
            np.maximum.reduce([mag[k : len(mag) - HORIZON + 1 + k] for k in range(HORIZON)])
            >= threshold
        )
    return out


def neighbors(x):
    """3x3 cell sum, with zero outside the declared grid."""
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    return sum(
        padded[:, i : i + x.shape[1], j : j + x.shape[2]] for i in range(3) for j in range(3)
    )


def build_daily(frame, end_exclusive=None):
    frame = validate_catalog(frame)
    if frame.empty:
        raise ValueError("No regional records")
    start = frame.date.min().normalize()
    end = (
        pd.Timestamp(end_exclusive)
        if end_exclusive is not None
        else frame.date.max().normalize() + pd.Timedelta(days=1)
    )
    frame = frame[frame.date < end].copy()
    dates = pd.date_range(start, end - pd.Timedelta(days=1), freq="D")
    if len(dates) < LOOKBACK + 1:
        raise ValueError("At least 91 calendar days are required")
    n = len(dates)
    day = (frame.date - start).dt.days.to_numpy()
    mag = frame.magnitude.to_numpy()
    energy = np.power(10.0, 4.8 + 1.5 * mag)
    # Original seven channels preserved in their original order for legacy adapters.
    regional = np.zeros((n, 9), np.float32)
    for channel, mask in enumerate([mag < 2, (mag >= 2) & (mag < 3), mag >= 3]):
        np.add.at(regional[:, channel], day[mask], 1)
    np.maximum.at(regional[:, 3], day, mag)
    np.add.at(regional[:, 4], day, energy)
    for channel, col in [(5, "latitude"), (6, "longitude")]:
        regional[:, channel] = (
            frame.set_index("date")[col].resample("D").std().reindex(dates).fillna(-1).values
        )
    np.add.at(regional[:, 7], day, 1)
    np.add.at(regional[:, 8], day[mag >= 4], 1)
    h, w = GRID.shape
    grid = np.zeros((n, h, w, 4), np.float32)
    la, lo, keep = GRID.indices(frame.latitude, frame.longitude)
    ix = (day[keep], la[keep], lo[keep])
    np.add.at(grid[..., 0], ix, 1)
    np.maximum.at(grid[..., 1], ix, mag[keep])
    np.add.at(grid[..., 2], ix, energy[keep])
    np.add.at(grid[..., 3], ix, (mag[keep] >= 3.5).astype(float))
    monthly = frame.groupby(frame.date.dt.to_period("M")).agg(
        events=("date", "size"), active_days=("date", lambda s: s.dt.normalize().nunique())
    )
    monthly = monthly.reindex(dates.to_period("M").unique(), fill_value=0)
    monthly["suspect"] = (monthly.events < 25) | (monthly.active_days < 7)
    # Heuristic screen for months with suspiciously few events; not a completeness estimate.
    suspect = monthly.suspect.reindex(dates.to_period("M")).to_numpy()
    clean = rolling_past(suspect.astype(float), LOOKBACK) == 0
    for offset in range(HORIZON):
        clean[: n - offset] &= ~suspect[offset:]
    clean[:LOOKBACK] = False
    clean[max(n - HORIZON + 1, 0) :] = False
    return {
        "frame": frame,
        "dates": dates,
        "regional": regional,
        "grid": grid,
        "clean": clean,
        "monthly_quality": monthly.reset_index().rename(
            columns={"index": "month", "date": "month"}
        ),
        "y_regional": forward_targets(regional[:, 3], 4.0),
        "y_spatial": forward_targets(grid[..., 1], 3.5),
    }


def make_features(daily, task):
    names, values = [], []

    def add(name, value, log=True):
        names.append(name)
        values.append(np.log1p(np.maximum(value, 0)) if log else value)

    if task == "regional":
        x = daily["regional"]
        for k in [1, 3, 7, 14, 30, 90]:
            sums = rolling_past(x, k)
            for j in [0, 1, 2, 4, 7, 8]:
                add(f"channel_{j}_sum_{k}", sums[:, j])
            add(f"max_magnitude_{k}", rolling_past(x[:, 3], k, True), False)
            add(f"active_days_{k}", rolling_past((x[:, 7] > 0).astype(float), k))
        rate = rolling_past(x[:, 8], 90) / 90
        baseline = -np.expm1(-7 * rate)
        persistence = rolling_past(x[:, 3], 7, True) >= 4
        features = np.stack(values, axis=-1).astype(np.float32)
    else:
        x = daily["grid"]
        for label, count, energy, targets, magnitude in [
            ("cell", x[..., 0], x[..., 2], x[..., 3], x[..., 1]),
            (
                "neighbor",
                neighbors(x[..., 0]),
                neighbors(x[..., 2]),
                neighbors(x[..., 3]),
                x[..., 1],
            ),
        ]:
            for k in [1, 7, 30, 90]:
                for name, a in [("count", count), ("energy", energy), ("m35", targets)]:
                    add(f"{label}_{name}_{k}", rolling_past(a, k))
                if label == "cell":
                    add(f"max_magnitude_{k}", rolling_past(magnitude, k, True), False)
        # Expanding background uses only events strictly before each reference date.
        prior = np.cumsum(x[..., 3], axis=0, dtype=np.float64) - x[..., 3]
        prior /= np.maximum(np.arange(len(x)), 1)[:, None, None]
        add("background_rate", prior)
        la, lo = GRID.edges
        a, b = np.meshgrid((la[:-1] + la[1:]) / 2, (lo[:-1] + lo[1:]) / 2, indexing="ij")
        add("latitude", np.broadcast_to(a, x.shape[:3]), False)
        add("longitude", np.broadcast_to(b, x.shape[:3]), False)
        rate = (rolling_past(x[..., 3], 90) + 90 * prior) / 180
        baseline = -np.expm1(-7 * rate)
        persistence = rolling_past(x[..., 1], 7, True) >= 3.5
        features = np.stack(values, axis=-1).astype(np.float32)
    return (
        features,
        names,
        np.clip(baseline, 0, 1).astype(np.float32),
        persistence.astype(np.float32),
    )


def split_masks(dates, clean):
    """Each fitting/selection block ends before its labels can enter the next block."""
    blocks = {
        "train": ("2004-01-01", "2015-01-01"),
        "validation": ("2015-01-01", "2018-01-01"),
        "refit": ("2004-01-01", "2023-01-01"),
        "calibration": ("2023-01-01", "2023-10-01"),
        "threshold": ("2023-10-01", "2024-01-01"),
        "test": ("2024-01-01", "2026-01-01"),
    }
    masks = {
        name: np.asarray((dates >= a) & (dates + pd.Timedelta(days=HORIZON) <= b) & clean)
        for name, (a, b) in blocks.items()
    }
    if any(not m.any() for m in masks.values()):
        raise ValueError("Catalog does not cover every predeclared chronological block")
    return masks


def schema():
    return {
        "version": SCHEMA_VERSION,
        "grid": asdict(GRID),
        "lookback_days": LOOKBACK,
        "horizon_days": HORIZON,
        "input_interval": "[reference-90d, reference)",
        "target_interval": "[reference, reference+7d)",
        "timezone": "Europe/Istanbul",
        "spatial_edges": "left inclusive, right exclusive",
        "regional_bounds": [39, 42, 25, 31.5],
        "regional_target": 4.0,
        "spatial_target": 3.5,
        "quality_policy": "Exclude windows touching months with <25 regional events or <7 active days. Heuristic; source completeness is unverified.",
    }
