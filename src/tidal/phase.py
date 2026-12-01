"""Tidal phase (Tanaka 2002): linear interpolation between consecutive extrema.

Phase 0 deg is a stress peak, -180 deg the preceding trough, +180 deg the next trough.
"""
import numpy as np


def extrema(series):
    """Indices and kinds (+1 peak, -1 trough) of local extrema of a sampled series."""
    d = np.sign(np.diff(series))
    # Carry the previous slope sign over flat steps so plateaus count once.
    for i in np.where(d == 0)[0]:
        d[i] = d[i - 1] if i else 1
    turn = np.where(d[1:] != d[:-1])[0] + 1
    kind = np.where(d[turn - 1] > 0, 1, -1)
    return turn, kind


def phase_series(series):
    """Phase in degrees for every sample; NaN before the first and after the last extremum."""
    idx, kind = extrema(series)
    n = len(series)
    out = np.full(n, np.nan)
    pos = np.arange(n)
    j = np.searchsorted(idx, pos, side="right") - 1  # last extremum at or before sample
    ok = (j >= 0) & (j < len(idx) - 1)
    a, b = idx[j[ok]], idx[j[ok] + 1]
    frac = (pos[ok] - a) / (b - a)
    rising = kind[j[ok]] == -1
    out[ok] = np.where(rising, -180.0 + 180.0 * frac, 180.0 * frac)
    return out
