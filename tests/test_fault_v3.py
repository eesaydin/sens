import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad

from src.fault_forecasting.common import utc
from src.fault_forecasting.data import asof_catalog, canonical, covered, labels, regional_features
from src.fault_forecasting.etas import ETASModel
from src.fault_forecasting.evaluation import paired_interval, scores
from src.fault_forecasting.geometry import FaultGeometry, xy
from src.fault_forecasting.models import state_features
from src.fault_forecasting.state import gnss_state


def geometry():
    return FaultGeometry(
        {
            "features": [
                {
                    "properties": {"idfs": "TRCF045", "srmin": 14.6, "srmax": 26.3},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[26.8, 40.7], [28, 40.8], [29.3, 40.8]],
                    },
                }
            ]
        }
    )


def catalog():
    return canonical(
        pd.DataFrame(
            {
                "eventID": ["1", "2", "3"],
                "date": ["2025-04-23T09:49:10", "2025-04-24T00:00:00", "2025-05-01T00:00:00"],
                "latitude": [40.8] * 3,
                "longitude": [28.2] * 3,
                "magnitude": [6.2, 3, 4.2],
                "depth": [10] * 3,
                "type": ["MW", "ML", "MD"],
            }
        ),
        "2026-01-01",
    )


def synthetic_model():
    from etas.inversion import branching_ratio

    m = ETASModel()
    m.theta = {
        "log10_mu": -5,
        "log10_iota": None,
        "log10_k0": -3,
        "a": 1.5,
        "log10_c": -2,
        "omega": 0.25,
        "log10_tau": 3,
        "log10_d": 0,
        "gamma": 1,
        "rho": 1,
    }
    m.theta = {k: (float(v) if v is not None else None) for k, v in m.theta.items()}
    m.mc = 3.0
    m.beta = np.log(10)
    m.geometry = geometry()
    m.ratio = 1.0
    m.bg_weight = 0.0
    m.width = 5.0
    m.state_model = None
    m._make_grid()
    from etas.inversion import parameter_dict2array

    ratio = branching_ratio(parameter_dict2array(m.theta), m.beta)
    m.theta["log10_k0"] += np.log10(0.3 / ratio)
    m._make_grid()
    return m


class CausalV3Tests(unittest.TestCase):
    def test_utc_anchor_and_units(self):
        f = catalog()
        self.assertEqual(f.time.iloc[0], utc("2025-04-23 09:49:10"))
        self.assertEqual(labels(f, [utc("2025-04-23")], 7).tolist(), [1])
        self.assertEqual(labels(f, [utc("2025-04-24")], 7).tolist(), [0])
        self.assertEqual(labels(f, [utc("2025-04-24")], 30).tolist(), [1])
        self.assertGreater(regional_features(f, [utc("2025-04-25")])[0, 13], 0)

    def test_matched_features_reproduce_original_v2(self):
        from src.forecasting.data import build_daily, make_features

        f = catalog()
        f.loc[0, "time"] = utc("2025-01-01")
        original = f.rename(columns={"time": "date"}).copy()
        original["date"] = original.date.dt.tz_localize(None)
        daily = build_daily(original, end_exclusive="2025-06-01")
        features, _, _, _ = make_features(daily, "regional")
        dates = pd.DatetimeIndex(["2025-04-25", "2025-05-02"])
        expected = features[daily["dates"].get_indexer(dates)]
        np.testing.assert_allclose(regional_features(f, dates), expected, rtol=2e-6, atol=1e-6)

    def test_zero_event_source_response_keeps_coverage(self):
        from unittest.mock import patch

        from src.fault_forecasting.common import write_json
        from src.fault_forecasting.data import import_afad

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i, name in enumerate(["afad_historical_2004_2025", "afad_evaluation_2026"]):
                path = root / "data/raw" / name
                path.mkdir(parents=True)
                raw = (
                    [
                        {
                            "eventID": "1",
                            "date": "2025-04-23T09:49:10",
                            "latitude": 40.8,
                            "longitude": 28.2,
                            "magnitude": 6.2,
                            "depth": 10,
                            "type": "MW",
                        }
                    ]
                    if i == 0
                    else []
                )
                write_json(path / "raw.json", raw)
                write_json(
                    path / "manifest.json",
                    {
                        "status": "complete",
                        "retrieved_at": "2026-09-06",
                        "queries": [
                            {
                                "start": f"{2025+i}-01-01",
                                "end_exclusive": f"{2026+i}-01-01",
                                "raw_file": "raw.json",
                            }
                        ],
                    },
                )
            with patch("src.fault_forecasting.data.ROOT", root):
                events, coverage = import_afad()
            self.assertEqual(len(events), 1)
            self.assertTrue(covered(coverage, "2025-01-01", "2027-01-01"))

    def test_no_backfilled_revision_in_prospective(self):
        f = catalog()
        f.loc[0, "received_at"] = utc("2025-04-23T10:00:00")
        new = f.iloc[[0]].copy()
        new["magnitude"] = 7.0
        new["received_at"] = utc("2025-05-01")
        e = asof_catalog(pd.concat([f, new]), "2025-04-24", "prospective")
        self.assertEqual(e.magnitude.tolist(), [6.2])

    def test_future_catalog_does_not_change_features(self):
        f = catalog()
        b = f.copy()
        b.loc[2, "magnitude"] = 8
        np.testing.assert_array_equal(
            regional_features(f, [utc("2025-04-25")]), regional_features(b, [utc("2025-04-25")])
        )
        np.testing.assert_array_equal(
            state_features(f, geometry(), "2025-04-25"), state_features(b, geometry(), "2025-04-25")
        )

    def test_conversion_validity(self):
        f = catalog()
        self.assertEqual(f.mw_equivalent.iloc[0], 6.2)
        f.loc[1, "magnitude"] = 1.2
        raw = f.rename(columns={"event_id": "eventID", "time": "date", "magnitude_type": "type"})
        out = canonical(raw, "2026-01-01")
        self.assertTrue(np.isnan(out.mw_equivalent.iloc[1]))

    def test_missing_days_are_not_outcome_screen(self):
        coverage = [
            {"start": "2020-01-01", "end": "2020-02-01"},
            {"start": "2020-02-02", "end": "2020-03-01"},
        ]
        self.assertTrue(covered(coverage, "2020-01-02", "2020-01-31"))
        self.assertFalse(covered(coverage, "2020-01-02", "2020-02-04"))

    def test_weights_and_background(self):
        g = geometry()
        w = g.weights(xy([28.2, 28.2], [40.8, 42]), 2)
        np.testing.assert_allclose(w.sum(axis=1), 1)
        self.assertGreater(w[1, -1], 0.999)
        self.assertGreater(
            g.weights(xy([28.2], [40.9]), 10)[0, :-1].sum(),
            g.weights(xy([28.2], [40.9]), 2)[0, :-1].sum(),
        )

    def test_mesh_and_projection(self):
        g = geometry()
        self.assertTrue(all(x.length <= 10 + 1e-6 for x in g.lines))
        from src.fault_forecasting.geometry import ll

        p = np.array([[28.2, 40.8], [27.0, 40.5]])
        np.testing.assert_allclose(ll(xy(*p.T)), p, atol=1e-8)

    def test_gnss_future_and_staleness(self):
        dates = pd.date_range("2024-01-01", periods=150, tz="UTC")
        n = len(dates)
        f = pd.DataFrame(
            {
                "site": "ISTA",
                "time": dates,
                "received_at": utc("2026-01-01"),
                "longitude": 29.0,
                "latitude": 41.0,
                "east_mm": np.arange(n) * 0.01,
                "north_mm": np.arange(n) * 0.02,
                "up_mm": np.zeros(n),
            }
        )
        b = f.copy()
        b.loc[b.time >= utc("2024-04-15"), "east_mm"] = 9999
        self.assertEqual(gnss_state(f, "2024-04-15"), gnss_state(b, "2024-04-15"))
        self.assertFalse(gnss_state(f, "2025-01-01")[0]["available"])
        self.assertEqual(gnss_state(f, "2024-04-15", "prospective"), [])

    def test_incomplete_micro_catalog_is_unavailable(self):
        features = state_features(catalog(), geometry(), "2025-04-25")
        np.testing.assert_array_equal(features[:, :7], 0)
        np.testing.assert_array_equal(features[:, 10], 0)

    def test_frozen_artifact_corruption_is_rejected(self):
        from src.fault_forecasting.common import digest, write_json
        from src.fault_forecasting.integrity import verify

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifact = root / "fold.joblib"
            artifact.write_bytes(b"original model")
            write_json(root / "artifacts.json", {"hashes": {"fold.joblib": digest(artifact)}})
            artifact.write_bytes(b"changed model")
            with self.assertRaisesRegex(ValueError, "Frozen artifact changed"):
                verify(root)


class ETASV3Tests(unittest.TestCase):
    def test_time_normalization_and_published_integral(self):
        from etas.inversion import expected_aftershocks, parameter_dict2array

        m = synthetic_model()
        p = m.theta
        c = 10 ** p["log10_c"]
        tau = 10 ** p["log10_tau"]
        exact = quad(lambda x: np.exp(-x / tau) / (x + c) ** 1.25, 0, np.inf)[0]
        self.assertLess(abs(m.time_integral / exact - 1), 1e-4)
        published = expected_aftershocks(
            np.array([3.0, 4.0, 5.0]),
            [parameter_dict2array(p)[2:], m.mc - 0.05],
            no_start=True,
            no_end=True,
        )
        np.testing.assert_allclose(m.offspring(np.array([3.0, 4.0, 5.0])), published, rtol=1e-4)

    def test_shared_catalog_region_not_sum_probabilities(self):
        m = synthetic_model()
        f = catalog()
        s = m.simulate(f, "2025-04-24", n=256)
        np.testing.assert_array_equal(s["section_counts"].sum(axis=2), s["regional_counts"])
        self.assertTrue(np.all(s["regional_counts"][:, 0] <= s["regional_counts"][:, 1]))
        self.assertGreaterEqual(s["generated"], 0)

    def test_future_and_seed_invariance(self):
        m = synthetic_model()
        f = catalog()
        b = f.copy()
        b.loc[2, "magnitude"] = 8
        a = m.simulate(f, "2025-04-24", n=64)
        c = m.simulate(b, "2025-04-24", n=64)
        np.testing.assert_array_equal(a["regional_counts"], c["regional_counts"])

    def test_event_cap_invalidates_instead_of_truncating(self):
        m = synthetic_model()
        with self.assertRaises(RuntimeError):
            m.simulate(catalog(), "2025-04-24", n=64, event_cap=1)

    def test_synthetic_aggregate_parameter_recovery(self):
        m = synthetic_model()
        empty = catalog().iloc[:0]
        sim = m.simulate(empty, "2004-01-01", n=1, horizon=1600, seed=473, return_catalog=True)
        f = sim["catalog"]
        f["time"] = utc("2004-01-01") + pd.to_timedelta(f.days, unit="D")
        f["depth"] = 10.0
        f["event_id"] = np.arange(len(f)).astype(str)
        fit = ETASModel().fit(
            f, utc("2004-01-01") + pd.Timedelta(days=1600), m.geometry, max_iterations=40
        )
        self.assertTrue(fit.fit_info["converged"])
        self.assertLess(abs(fit.branching_ratio - 0.3), 0.2)
        self.assertLess(abs(fit.theta["log10_mu"] + 5), 0.35)


class EvaluationV3Tests(unittest.TestCase):
    def test_identical_paired_models(self):
        dates = pd.date_range("2020-01-01", periods=50, freq="7D")
        y = np.tile([0, 1], 25)
        p = np.full(50, 0.2)
        self.assertEqual(paired_interval(dates, y, p, p, repeats=20)["interval"], [0, 0])
        self.assertIsNone(scores(np.zeros(5), np.full(5, 0.1))["average_precision"])


if __name__ == "__main__":
    unittest.main()
