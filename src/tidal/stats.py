"""Circular statistics for tidal phase tests."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def schuster(phase_deg, weights=None):
    """Schuster test; weighted form uses p = exp(-|sum w e^{i phi}|^2 / sum w^2)."""
    ph = np.deg2rad(np.asarray(phase_deg, float))
    w = np.ones_like(ph) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(ph) & np.isfinite(w) & (w > 0)
    ph, w = ph[ok], w[ok]
    s = np.sum(w * np.exp(1j * ph))
    r2 = float(np.abs(s) ** 2)
    sw2 = float(np.sum(w ** 2))
    return {"n": int(ok.sum()), "n_effective": float(w.sum() ** 2 / sw2), "R2": r2,
            "p": float(np.exp(-r2 / sw2)), "mean_phase_deg": float(np.rad2deg(np.angle(s)))}


def fit_cosine(phase_deg, weights=None):
    """MLE of f(phi) = (1 + a cos(phi - phi0)) / 2pi, a in [0, 1)."""
    ph = np.deg2rad(np.asarray(phase_deg, float))
    w = np.ones_like(ph) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(ph) & np.isfinite(w)
    ph, w = ph[ok], w[ok]
    m = np.sum(w * np.exp(1j * ph)) / w.sum()
    start = [min(0.9, 2 * abs(m)), float(np.angle(m))]

    def nll(z):
        return -np.sum(w * np.log1p(z[0] * np.cos(ph - z[1])))

    res = minimize(nll, start, bounds=[(0, 0.999), (-2 * np.pi, 2 * np.pi)], method="L-BFGS-B")
    a, p0 = res.x
    return float(a), float((np.rad2deg(p0) + 180) % 360 - 180)


def bootstrap_cosine(phase_deg, weights=None, repeats=1000, seed=42):
    rng = np.random.default_rng(seed)
    ph = np.asarray(phase_deg, float)
    w = np.ones_like(ph) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(ph) & np.isfinite(w)
    ph, w = ph[ok], w[ok]
    a_hat, p_hat = fit_cosine(ph, w)
    a_s, d_s = [], []
    for _ in range(repeats):
        i = rng.integers(0, len(ph), len(ph))
        a, p0 = fit_cosine(ph[i], w[i])
        a_s.append(a)
        d_s.append((p0 - p_hat + 180) % 360 - 180)
    return {"a": a_hat, "a_ci95": [float(np.quantile(a_s, .025)), float(np.quantile(a_s, .975))],
            "phi0_deg": p_hat, "phi0_ci95": [float(p_hat + np.quantile(d_s, .025)), float(p_hat + np.quantile(d_s, .975))]}


def null_schuster(null_phase_deg, weights=None, observed_r2=None):
    """Monte Carlo null from random event times: each column is one replicate."""
    w = None if weights is None else np.asarray(weights, float)
    r2 = []
    for k in range(null_phase_deg.shape[1]):
        r2.append(schuster(null_phase_deg[:, k], w)["R2"])
    r2 = np.asarray(r2)
    out = {"replicates": len(r2), "null_R2_median": float(np.median(r2))}
    if observed_r2 is not None:
        out["p"] = float((1 + np.sum(r2 >= observed_r2)) / (1 + len(r2)))
    return out


def centered_null(phase_deg, null_phase_deg):
    """Excess of the observed resultant over its expectation under a Monte Carlo null.

    Corrects the Schuster test when phases are not uniform in time (e.g. unequal rise and
    fall durations, or a preserved time-of-day pattern): the statistic is
    |S_obs - E[S]|^2 with E[S] the null mean resultant; p from the null replicates.
    """
    obs = np.deg2rad(np.asarray(phase_deg, float))
    null = np.deg2rad(np.asarray(null_phase_deg, float))
    ok = np.isfinite(obs) & np.all(np.isfinite(null), axis=1)
    obs, null = obs[ok], null[ok]
    z_null = np.exp(1j * null)
    expected = z_null.mean(axis=1).sum()
    s_obs = np.exp(1j * obs).sum()
    s_null = z_null.sum(axis=0)
    stat = abs(s_obs - expected) ** 2
    null_stat = np.abs(s_null - expected) ** 2
    excess = s_obs - expected
    n = len(obs)
    return {"n": int(n), "p": float((1 + np.sum(null_stat >= stat)) / (1 + len(null_stat))),
            "excess_a": float(2 * abs(excess) / n), "excess_phase_deg": float(np.rad2deg(np.angle(excess))),
            "null_bias_a": float(2 * abs(expected) / n), "null_bias_phase_deg": float(np.rad2deg(np.angle(expected))),
            "detectable_a_p05": float(2 * np.sqrt(np.quantile(null_stat, .95)) / n),
            "replicates": int(len(null_stat))}


def e_process(phase_deg, null_phase_deg, a_alt, phi_pred_deg):
    """Anytime-valid evidence for f1 = f0 (1 + a cos(phi - phi_pred)) against the null f0.

    phase_deg must be in time order. Each event contributes the likelihood ratio
    (1 + a cos(phi_i - phi_pred)) / (1 + a E0[cos(phi - phi_pred)]), with E0 taken from that
    event's null replicates, so E0[LR_i] = 1 under the null and the running product is a
    test martingale: P(sup E >= 1/alpha) <= alpha however often it is inspected (Ville).
    Also returns the directional score z (fixed-sample, one-sided).
    """
    phi = np.deg2rad(np.asarray(phase_deg, float))
    null = np.deg2rad(np.asarray(null_phase_deg, float))
    p0 = np.deg2rad(phi_pred_deg)
    ok = np.isfinite(phi) & np.all(np.isfinite(null), axis=1)
    phi, null = phi[ok], null[ok]
    c = np.cos(phi - p0)
    cn = np.cos(null - p0)
    m, v = cn.mean(axis=1), cn.var(axis=1)
    log_lr = np.log1p(a_alt * c) - np.log1p(a_alt * m)
    path = np.cumsum(log_lr)
    score = float(np.sum(c - m))
    z = score / np.sqrt(np.sum(v)) if len(c) else float("nan")
    return {"n": int(len(c)), "log_e": float(path[-1]) if len(path) else 0.0,
            "e_value": float(np.exp(path[-1])) if len(path) else 1.0,
            "max_e_so_far": float(np.exp(path.max())) if len(path) else 1.0,
            "log_e_path": path, "directional_z": float(z), "directional_p": float(norm.sf(z)),
            "ok_mask": ok}


def one_sided_binomial(successes, expected_probs):
    """Normal approximation to a Poisson-binomial count; H1: more successes than expected."""
    p = np.asarray(expected_probs, float)
    mu, var = p.sum(), np.sum(p * (1 - p))
    z = (successes - mu) / np.sqrt(var)
    return {"observed": int(successes), "expected": float(mu), "z": float(z), "p": float(norm.sf(z)),
            "observed_fraction": float(successes / len(p)), "expected_fraction": float(p.mean())}


def uniform_mean_test(u):
    """H1: mean of percentiles > 0.5 (uniform null)."""
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    z = (u.mean() - 0.5) / np.sqrt(1 / 12 / len(u))
    return {"n": len(u), "mean_percentile": float(u.mean()), "z": float(z), "p": float(norm.sf(z))}


def holm(pvalues):
    names = list(pvalues)
    order = sorted(names, key=lambda k: pvalues[k])
    adjusted, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[k]))
        adjusted[k] = running
    return adjusted
