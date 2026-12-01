"""Solid-earth body-tide stress and its projection onto a fault plane.

Degree-2 tidal potential W of each body, Love-number surface displacement
u = (h W / g) r + (l / g) grad_h W, surface strain from u, and plane stress
(traction-free surface) in a local North-East-Down frame. Ocean loading is
not included.
"""
import numpy as np
from .ephemeris import EARTH_RADIUS_M, bodies

LOVE_H = 0.6078
LOVE_L = 0.0847
GRAVITY = 9.81
SHEAR_MODULUS = 30e9
POISSON = 0.25


def potential_derivatives(lat, lon, body_list):
    """W and its colatitude/longitude derivatives at one site for a time series.

    Returns dict of arrays: W, Wt, Wl, Wtt, Wll, Wtl (t = colatitude, l = longitude).
    """
    th = np.deg2rad(90.0 - lat)
    la = np.deg2rad(lon)
    s = np.array([np.sin(th) * np.cos(la), np.sin(th) * np.sin(la), np.cos(th)])
    e_t = np.array([np.cos(th) * np.cos(la), np.cos(th) * np.sin(la), -np.sin(th)])
    s_l = np.array([-np.sin(th) * np.sin(la), np.sin(th) * np.cos(la), 0.0])
    s_ll = np.array([-np.sin(th) * np.cos(la), -np.sin(th) * np.sin(la), 0.0])
    s_tl = np.array([-np.cos(th) * np.sin(la), np.cos(th) * np.cos(la), 0.0])
    out = {k: 0.0 for k in ("W", "Wt", "Wl", "Wtt", "Wll", "Wtl")}
    for gm, unit, dist in body_list:
        K = gm * EARTH_RADIUS_M ** 2 / dist ** 3
        c = unit @ s
        ct, cl = unit @ e_t, unit @ s_l
        ctt, cll, ctl = -c, unit @ s_ll, unit @ s_tl
        out["W"] = out["W"] + K * (1.5 * c * c - 0.5)
        out["Wt"] = out["Wt"] + 3 * K * c * ct
        out["Wl"] = out["Wl"] + 3 * K * c * cl
        out["Wtt"] = out["Wtt"] + 3 * K * (ct * ct + c * ctt)
        out["Wll"] = out["Wll"] + 3 * K * (cl * cl + c * cll)
        out["Wtl"] = out["Wtl"] + 3 * K * (ct * cl + c * ctl)
    return out


def surface_stress(lat, lon, d, moon=True, sun=True, body_list=None):
    """Horizontal tidal stress (Pa) at a site: sigma_NN, sigma_EE, sigma_NE; tension positive."""
    if body_list is None:
        body_list = bodies(d, moon=moon, sun=sun)
    p = potential_derivatives(lat, lon, body_list)
    th = np.deg2rad(90.0 - lat)
    sin_t, cot_t = np.sin(th), np.cos(th) / np.sin(th)
    scale = 1.0 / (EARTH_RADIUS_M * GRAVITY)
    e_tt = scale * (LOVE_L * p["Wtt"] + LOVE_H * p["W"])
    e_ll = scale * (LOVE_L * (p["Wll"] / sin_t ** 2 + cot_t * p["Wt"]) + LOVE_H * p["W"])
    e_tl = scale * LOVE_L / sin_t * (p["Wtl"] - cot_t * p["Wl"])
    e_nn, e_ee, e_ne = e_tt, e_ll, -e_tl  # north = -colatitude direction
    young = 2 * SHEAR_MODULUS * (1 + POISSON)
    k = young / (1 - POISSON ** 2)
    return k * (e_nn + POISSON * e_ee), k * (e_ee + POISSON * e_nn), 2 * SHEAR_MODULUS * e_ne


def fault_vectors(strike, dip, rake):
    """Aki & Richards normal (footwall to hanging wall) and slip vectors, North-East-Down."""
    phi, delta, lam = np.deg2rad([strike, dip, rake])
    normal = np.array([-np.sin(delta) * np.sin(phi), np.sin(delta) * np.cos(phi), -np.cos(delta)])
    slip = np.array([np.cos(lam) * np.cos(phi) + np.cos(delta) * np.sin(lam) * np.sin(phi),
                     np.cos(lam) * np.sin(phi) - np.cos(delta) * np.sin(lam) * np.cos(phi),
                     -np.sin(lam) * np.sin(delta)])
    return normal, slip


def resolve(s_nn, s_ee, s_ne, strike, dip, rake):
    """Shear stress in the slip direction and normal stress (tension positive) on the plane."""
    n, d = fault_vectors(strike, dip, rake)
    shear = d[0] * (s_nn * n[0] + s_ne * n[1]) + d[1] * (s_ne * n[0] + s_ee * n[1])
    normal = n[0] * (s_nn * n[0] + s_ne * n[1]) + n[1] * (s_ne * n[0] + s_ee * n[1])
    return shear, normal


def coulomb(s_nn, s_ee, s_ne, strike, dip, rake, friction=0.4):
    shear, normal = resolve(s_nn, s_ee, s_ne, strike, dip, rake)
    return shear + friction * normal
