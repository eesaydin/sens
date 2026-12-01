"""Low-precision geocentric Moon and Sun positions in an Earth-fixed frame.

Moon: Astronomical Almanac low-precision series (~0.3 deg longitude, ~0.2 deg
latitude, ~0.003 deg parallax). Sun: Astronomical Almanac solar coordinates
(~0.01 deg). Earth rotation uses GMST from UTC; the UT1-UTC offset (<1 s) and
precession of the equinox between J2000 and date are absorbed in the
equinox-of-date formulas used here. These errors change tidal stress by well
under 1 percent.
"""
import numpy as np
import pandas as pd

J2000 = pd.Timestamp("2000-01-01 12:00:00", tz="UTC")
EARTH_RADIUS_M = 6.371e6
AU_M = 1.495978707e11
GM_MOON = 4.902800e12
GM_SUN = 1.32712440018e20


def days_since_j2000(times):
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    return (t - J2000).total_seconds().to_numpy() / 86400.0


def _sin(deg):
    return np.sin(np.deg2rad(deg))


def _cos(deg):
    return np.cos(np.deg2rad(deg))


def moon_ecliptic(d):
    """Ecliptic longitude, latitude (deg) and distance (m) of the Moon."""
    T = d / 36525.0
    lon = (218.32 + 481267.881 * T
           + 6.29 * _sin(135.0 + 477198.87 * T) - 1.27 * _sin(259.3 - 413335.36 * T)
           + 0.66 * _sin(235.7 + 890534.22 * T) + 0.21 * _sin(269.9 + 954397.70 * T)
           - 0.19 * _sin(357.5 + 35999.05 * T) - 0.11 * _sin(186.5 + 966404.05 * T))
    lat = (5.13 * _sin(93.3 + 483202.03 * T) + 0.28 * _sin(228.2 + 960400.87 * T)
           - 0.28 * _sin(318.3 + 6003.18 * T) - 0.17 * _sin(217.6 - 407332.20 * T))
    parallax = (0.9508 + 0.0518 * _cos(134.9 + 477198.85 * T) + 0.0095 * _cos(259.2 - 413335.38 * T)
                + 0.0078 * _cos(235.7 + 890534.23 * T) + 0.0028 * _cos(269.9 + 954397.70 * T))
    distance = EARTH_RADIUS_M / _sin(parallax)
    return lon, lat, distance


def sun_ecliptic(d):
    """Ecliptic longitude, latitude (deg) and distance (m) of the Sun."""
    L = 280.460 + 0.9856474 * d
    g = 357.528 + 0.9856003 * d
    lon = L + 1.915 * _sin(g) + 0.020 * _sin(2 * g)
    distance = (1.00014 - 0.01671 * _cos(g) - 0.00014 * _cos(2 * g)) * AU_M
    return lon, np.zeros_like(lon), distance


def gmst_deg(d):
    return (280.46061837 + 360.98564736629 * d) % 360.0


def earth_fixed_unit(lon_ecl, lat_ecl, d):
    """Unit vector (x toward Greenwich, z toward north pole) from ecliptic coordinates."""
    eps = np.deg2rad(23.439 - 4.0e-7 * d)
    l, b = np.deg2rad(lon_ecl), np.deg2rad(lat_ecl)
    x = np.cos(b) * np.cos(l)
    y = np.cos(eps) * np.cos(b) * np.sin(l) - np.sin(eps) * np.sin(b)
    z = np.sin(eps) * np.cos(b) * np.sin(l) + np.cos(eps) * np.sin(b)
    theta = np.deg2rad(gmst_deg(d))
    xf = x * np.cos(theta) + y * np.sin(theta)
    yf = -x * np.sin(theta) + y * np.cos(theta)
    return np.stack([xf, yf, z], axis=-1)


def bodies(d, moon=True, sun=True):
    """List of (GM, Earth-fixed unit vector [n,3], distance [n]) for the selected bodies."""
    out = []
    if moon:
        lon, lat, r = moon_ecliptic(d)
        out.append((GM_MOON, earth_fixed_unit(lon, lat, d), r))
    if sun:
        lon, lat, r = sun_ecliptic(d)
        out.append((GM_SUN, earth_fixed_unit(lon, lat, d), r))
    return out
