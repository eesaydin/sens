import unittest

import numpy as np
import pandas as pd

from src.tidal.ephemeris import bodies, days_since_j2000
from src.tidal.phase import phase_series
from src.tidal.stress import GRAVITY, LOVE_H, potential_derivatives, resolve, surface_stress

HOURS = {"M2": 12.4206012, "S2": 12.0, "N2": 12.6583482, "K1": 23.9344696, "O1": 25.8193417}


def harmonic_amplitudes(t_hours, y):
    cols = [np.ones_like(t_hours)]
    for p in HOURS.values():
        w = 2 * np.pi / p
        cols += [np.cos(w * t_hours), np.sin(w * t_hours)]
    coef, *_ = np.linalg.lstsq(np.column_stack(cols), y, rcond=None)
    return {k: float(np.hypot(coef[1 + 2 * i], coef[2 + 2 * i])) for i, k in enumerate(HOURS)}


class TidalPhysicsTest(unittest.TestCase):
    def setUp(self):
        self.times = pd.date_range("2020-01-01", "2021-01-01", freq="15min", tz="UTC")
        self.d = days_since_j2000(self.times)
        self.t_hours = (self.d - self.d[0]) * 24

    def test_equilibrium_constituents_match_cartwright_tayler(self):
        lat, lon = 40.7, 29.0
        W = potential_derivatives(lat, lon, bodies(self.d))["W"]
        amp = harmonic_amplitudes(self.t_hours, W / GRAVITY)
        c2, s2 = np.cos(np.deg2rad(lat)) ** 2, np.sin(np.deg2rad(2 * lat))
        expected = {"M2": 0.24233 * c2, "S2": 0.11274 * c2, "K1": 0.14156 * s2, "O1": 0.10051 * s2}
        for k, v in expected.items():
            self.assertAlmostEqual(amp[k] / v, 1.0, delta=0.04, msg=k)
        self.assertAlmostEqual(LOVE_H * amp["M2"], LOVE_H * expected["M2"], delta=0.005)

    def test_analytic_derivatives_match_finite_differences(self):
        b = bodies(self.d[:500])
        lat, lon, h = 40.7, 29.0, 1e-3
        p = potential_derivatives(lat, lon, b)
        dth = np.rad2deg(h)
        up, dn = (
            potential_derivatives(lat - dth, lon, b)["W"],
            potential_derivatives(lat + dth, lon, b)["W"],
        )
        east, west = (
            potential_derivatives(lat, lon + dth, b)["W"],
            potential_derivatives(lat, lon - dth, b)["W"],
        )
        np.testing.assert_allclose(p["Wt"], (up - dn) / (2 * h), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(p["Wl"], (east - west) / (2 * h), rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(p["Wtt"], (up - 2 * p["W"] + dn) / h**2, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(
            p["Wll"], (east - 2 * p["W"] + west) / h**2, rtol=1e-3, atol=1e-4
        )

    def test_areal_strain_identity_for_degree_two(self):
        # On a sphere the horizontal Laplacian of a degree-2 potential is -6 W / a^2,
        # so areal strain must equal (2h - 6l) W / (a g) (Melchior).
        from src.tidal.ephemeris import EARTH_RADIUS_M
        from src.tidal.stress import LOVE_L, POISSON, SHEAR_MODULUS

        lat, lon = 40.7, 29.0
        b = bodies(self.d[:2000])
        W = potential_derivatives(lat, lon, b)["W"]
        s_nn, s_ee, _ = surface_stress(lat, lon, None, body_list=b)
        young = 2 * SHEAR_MODULUS * (1 + POISSON)
        areal = (s_nn + s_ee) * (1 - POISSON) / young
        expected = (2 * LOVE_H - 6 * LOVE_L) * W / (EARTH_RADIUS_M * GRAVITY)
        np.testing.assert_allclose(areal, expected, rtol=1e-9, atol=1e-15)

    def test_stress_magnitude_is_kilopascal_scale(self):
        s_nn, s_ee, s_ne = surface_stress(40.7, 29.0, self.d)
        peak = max(np.abs(s_nn).max(), np.abs(s_ee).max(), np.abs(s_ne).max())
        self.assertTrue(500 < peak < 10000, peak)

    def test_dextral_east_west_fault_loaded_by_nw_se_compression(self):
        shear, normal = resolve(0.0, 0.0, 1.0, strike=90, dip=90, rake=180)
        self.assertAlmostEqual(shear, 1.0)
        self.assertAlmostEqual(normal, 0.0)
        shear, _ = resolve(0.0, 0.0, 1.0, strike=90, dip=90, rake=0)
        self.assertAlmostEqual(shear, -1.0)

    def test_phase_of_sinusoid(self):
        t = np.arange(0, 1000.0)
        ph = phase_series(np.cos(2 * np.pi * t / 100))
        expected = (360 * t / 100 + 180) % 360 - 180
        ok = np.isfinite(ph)
        err = (ph[ok] - expected[ok] + 180) % 360 - 180
        self.assertLess(np.abs(err).max(), 1e-6)


class CenteredNullTest(unittest.TestCase):
    def test_biased_null_is_not_mistaken_for_a_signal(self):
        from src.tidal.stats import centered_null, schuster

        rng = np.random.default_rng(0)
        # Phases drawn from the same non-uniform law as the null: Schuster fires, centered test does not.
        draw = lambda size: np.rad2deg(rng.vonmises(0.0, 0.3, size=size))
        obs, null = draw(3000), draw((3000, 400))
        self.assertLess(schuster(obs)["p"], 1e-3)
        self.assertGreater(centered_null(obs, null)["p"], 0.05)

    def test_real_modulation_is_detected(self):
        from src.tidal.stats import centered_null

        rng = np.random.default_rng(1)
        null = rng.uniform(-180, 180, size=(4000, 400))
        u = rng.uniform(-180, 180, 20000)
        keep = rng.random(20000) < (1 + 0.3 * np.cos(np.deg2rad(u))) / 1.3
        obs = u[keep][:4000]
        r = centered_null(obs, null)
        self.assertLess(r["p"], 0.01)
        self.assertAlmostEqual(r["excess_a"], 0.3, delta=0.08)


class EProcessTest(unittest.TestCase):
    def test_null_e_value_stays_small_and_alternative_grows(self):
        from src.tidal.stats import e_process

        rng = np.random.default_rng(5)
        draw = lambda size: np.rad2deg(rng.vonmises(0.5, 0.4, size=size))  # biased null law
        null = draw((3000, 300))
        crossings = 0
        for _ in range(40):
            crossings += e_process(draw(3000), null, 0.05, -10)["max_e_so_far"] >= 20
        self.assertLessEqual(crossings, 4)  # Ville: P(cross) <= 0.05
        u = rng.uniform(-180, 180, 60000)
        keep = rng.random(60000) < (1 + 0.3 * np.cos(np.deg2rad(u + 10))) / 1.3
        alt = u[keep][:3000]
        r = e_process(alt, rng.uniform(-180, 180, (3000, 300)), 0.05, -10)
        self.assertGreater(r["e_value"], 20)
        self.assertLess(r["directional_p"], 1e-3)


class BlastFlagTest(unittest.TestCase):
    def test_quarry_schedule_flagged_and_daytime_aftershock_burst_not(self):
        from src.cleaning.blasts import flag_blasts

        rng = np.random.default_rng(3)
        n_bg = 6000
        start = pd.Timestamp("2010-01-01", tz="UTC")
        bg_t = start + pd.to_timedelta(rng.uniform(0, 3650, n_bg), unit="D")
        bg = pd.DataFrame(
            {
                "time": bg_t,
                "latitude": rng.uniform(40.0, 41.0, n_bg),
                "longitude": rng.uniform(27.0, 29.0, n_bg),
                "magnitude": 2.0,
            }
        )
        # Quarry at (40.5, 28.0): one blast at 12:xx local on 400 different weekdays.
        days = pd.date_range("2010-01-04", periods=2000, freq="D", tz="Europe/Istanbul")
        days = days[days.weekday < 6][:400]
        q_t = (
            days
            + pd.Timedelta(hours=12)
            + pd.to_timedelta(rng.uniform(0, 50, len(days)), unit="min")
        ).tz_convert("UTC")
        quarry = pd.DataFrame(
            {
                "time": q_t,
                "latitude": 40.5 + rng.normal(0, 0.005, len(q_t)),
                "longitude": 28.0 + rng.normal(0, 0.005, len(q_t)),
                "magnitude": 1.8,
            }
        )
        # Aftershock burst at (40.8, 28.6): 150 events within 3 hours of 13:00 local on one day.
        b0 = pd.Timestamp("2015-06-10 13:00", tz="Europe/Istanbul").tz_convert("UTC")
        burst = pd.DataFrame(
            {
                "time": b0 + pd.to_timedelta(np.sort(rng.exponential(0.6, 150)), unit="h"),
                "latitude": 40.8 + rng.normal(0, 0.01, 150),
                "longitude": 28.6 + rng.normal(0, 0.01, 150),
                "magnitude": 2.2,
            }
        )
        cat = pd.concat([bg, quarry, burst], ignore_index=True)
        kind = np.r_[np.zeros(n_bg), np.ones(len(quarry)), np.full(150, 2)]
        p, _ = flag_blasts(cat)
        self.assertGreater(p[kind == 1].mean(), 0.8)
        # A single-day aftershock burst must not look like a quarry; the residual
        # probability is neighbourhood sampling noise (0-0.05 across seeds).
        self.assertLess(p[kind == 2].mean(), 0.1)
        self.assertEqual(np.median(p[kind == 2]), 0.0)
        self.assertLess(p[kind == 0].mean(), 0.01)


if __name__ == "__main__":
    unittest.main()
