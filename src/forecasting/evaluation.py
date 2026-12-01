"""Validation-only choices, probability scores, and paired time-block uncertainty."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def choose_threshold(y, p, max_alarm_fraction=None):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    if np.unique(y).size != 2:
        raise ValueError("Threshold selection requires positive and negative validation labels")
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    if max_alarm_fraction is not None:
        if not 0 < max_alarm_fraction <= 1:
            raise ValueError("Alarm fraction must be in (0, 1]")
        alarm_fraction = (len(p) - np.searchsorted(np.sort(p), thresholds, side="left")) / len(p)
        feasible = alarm_fraction <= max_alarm_fraction
        if not feasible.any():
            return float(np.nextafter(p.max(), np.inf))
        f1[~feasible] = -1
    # Highest threshold among ties avoids extra alarms with no F1 improvement.
    idx = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
    return float(thresholds[idx])


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate_fit(y, p):
    if np.unique(y).size != 2:
        raise ValueError("Calibration requires both label classes")
    return LogisticRegression(C=1.0, max_iter=200, random_state=42).fit(
        logit(p), np.asarray(y).ravel()
    )


def calibrated(p, model):
    if model is None:
        return np.asarray(p)
    return model.predict_proba(logit(p))[:, 1].reshape(np.shape(p))


def scores(y, p, threshold):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    if (
        y.size == 0
        or np.any((y != 0) & (y != 1))
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Invalid evaluation labels or probabilities")
    binary = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, binary, labels=[0, 1]).ravel()
    return {
        "n": len(y),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "precision": float(precision_score(y, binary, zero_division=0)),
        "recall": float(recall_score(y, binary, zero_division=0)),
        "f1": float(f1_score(y, binary, zero_division=0)),
        "average_precision": float(average_precision_score(y, p)) if y.any() else 0.0,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "accuracy": float((binary == y).mean()),
        "alarm_fraction": float(binary.mean()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def reliability(y, p):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    # Quantile bins remain informative for rare spatial targets.
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    rows = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (p >= a) & ((p <= b) if i == len(edges) - 2 else (p < b))
        if m.any():
            rows.append(
                {
                    "n": int(m.sum()),
                    "mean_score": float(p[m].mean()),
                    "observed_rate": float(y[m].mean()),
                }
            )
    return rows


def paired_block_interval(y, a, b, ta, tb, repeats=400, block=30):
    """Paired contiguous blocks of reference dates; retain all cells together."""
    y = np.asarray(y).reshape(len(y), -1).astype(bool)
    a, b = np.asarray(a).reshape(y.shape), np.asarray(b).reshape(y.shape)

    def daily_stats(p, t):
        z = p >= t
        return np.column_stack(
            [(z & y).sum(1), (z & ~y).sum(1), (~z & y).sum(1), ((p - y) ** 2).sum(1)]
        )

    sa, sb = daily_stats(a, ta), daily_stats(b, tb)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(repeats):
        starts = rng.integers(0, len(y), size=int(np.ceil(len(y) / block)))
        ix = ((starts[:, None] + np.arange(block)) % len(y)).ravel()[: len(y)]
        va, vb = sa[ix].sum(0), sb[ix].sum(0)
        fa = 2 * va[0] / max(2 * va[0] + va[1] + va[2], 1)
        fb = 2 * vb[0] / max(2 * vb[0] + vb[1] + vb[2], 1)
        deltas.append([fa - fb, (va[3] - vb[3]) / y.size])
    ci = np.quantile(deltas, [0.025, 0.975], axis=0)
    return {
        "f1_difference_95pct": ci[:, 0].tolist(),
        "brier_difference_95pct": ci[:, 1].tolist(),
        "block_days": block,
        "repeats": repeats,
        "method": "paired circular moving-block bootstrap; overlapping forecast windows are kept in date blocks",
    }
