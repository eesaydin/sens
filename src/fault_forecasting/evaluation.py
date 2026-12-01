"""Scores, paired block-bootstrap intervals and simulation-based consistency checks."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss


def scores(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    if not len(y) or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid score input")
    return {
        "windows": len(y),
        "positive_windows": int(y.sum()),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-8, 1 - 1e-8), labels=[0, 1]),
        "average_precision": average_precision_score(y, p) if y.sum() else None,
        "mean_probability": float(p.mean()),
        "observed_fraction": float(y.mean()),
    }


def paired_interval(dates, y, a, b, block_days=90, repeats=1000):
    dates = pd.DatetimeIndex(dates)
    y = np.asarray(y)
    a = np.asarray(a)
    b = np.asarray(b)
    delta = (a - y) ** 2 - (b - y) ** 2
    if len(y) < 2:
        return {"difference": float(delta.mean()), "interval": None}
    order = np.argsort(dates.asi8)
    d = delta[order]
    dates = dates[order]
    blocks = [
        np.flatnonzero((dates >= t) & (dates < t + pd.Timedelta(days=block_days))) for t in dates
    ]
    rng = np.random.default_rng(42)
    est = []
    for _ in range(repeats):
        chunks = []
        n = 0
        while n < len(d):
            block = blocks[rng.integers(len(blocks))]
            chunks.append(block)
            n += len(block)
        ix = np.concatenate(chunks)[: len(d)]
        est.append(d[ix].mean())
    return {
        "difference": float(delta.mean()),
        "interval": np.quantile(est, [0.025, 0.975]).tolist(),
        "block_days": block_days,
        "repeats": repeats,
    }


def consistency(simulation, observed_count, observed_space, observed_mag):
    # CSEP-style quantile scores against simulated catalogs (no per-cell Poisson assumption).
    def rank(samples, value):
        return float((np.sum(samples < value) + 0.5 * np.sum(samples == value)) / len(samples))

    counts = simulation["all_counts"][:, 1]
    space = simulation["spatial_counts"]
    mag = simulation["magnitude_counts"]

    def multinomial_stat(samples, observed):
        probs = (samples.sum(axis=0) + 0.5) / (samples.sum() + 0.5 * samples.shape[1])
        logp = np.log(probs)
        # Per-event log-likelihood, so the statistic does not scale with the event count.
        stats = np.divide(
            samples @ logp,
            samples.sum(axis=1),
            out=np.zeros(len(samples)),
            where=samples.sum(axis=1) > 0,
        )
        value = float(observed @ logp / max(observed.sum(), 1))
        return rank(stats, value)

    return {
        "number_quantile": rank(counts, observed_count),
        "spatial_conditional_quantile": multinomial_stat(space, observed_space),
        "magnitude_conditional_quantile": multinomial_stat(mag, observed_mag),
        "implementation": "CSEP-style empirical catalog diagnostics; not pyCSEP certification",
        "observed_events": int(observed_count),
    }


def reliability(y, p):
    edges = np.linspace(0, 1, 11)
    result = []
    for i in range(10):
        mask = (p >= edges[i]) & (p < (edges[i + 1] if i < 9 else 1.000001))
        if mask.any():
            result.append(
                {
                    "n": int(mask.sum()),
                    "mean_probability": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                }
            )
    return result
