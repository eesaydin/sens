import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.forecasting.afad import fetch_catalog
from src.forecasting.data import (
    GRID,
    build_daily,
    forward_targets,
    make_features,
    rolling_past,
    split_masks,
    validate_catalog,
)
from src.forecasting.evaluation import choose_threshold, paired_block_interval, scores
from src.forecasting.predict import predict_experiment


def fixture(n=240):
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=n),
            "latitude": 40.5,
            "longitude": 28.5,
            "magnitude": 2.5,
            "depth": 10.0,
        }
    )


class CausalDataTests(unittest.TestCase):
    def test_first_event_not_dependent_on_micro_magnitudes(self):
        frame = fixture()
        frame.loc[0, "magnitude"] = 5.0
        frame.loc[100, "magnitude"] = 1.0
        d = build_daily(frame)
        self.assertEqual(d["dates"][0], pd.Timestamp("2023-01-01"))
        self.assertEqual(d["regional"][0, 3], 5.0)

    def test_zero_event_days_and_calendar_end_are_retained(self):
        frame = fixture()
        frame = frame.drop([10, 11, 239])
        d = build_daily(frame, end_exclusive="2023-08-29")
        self.assertEqual(d["regional"][10, 7], 0)
        self.assertEqual(d["dates"][-1], pd.Timestamp("2023-08-28"))

    def test_first_and_seventh_forecast_days_included_eighth_excluded(self):
        for event_day, expected in [(30, 1), (36, 1), (37, 0)]:
            mag = np.zeros(50)
            mag[event_day] = 4.5
            self.assertEqual(forward_targets(mag, 4)[30], expected)
        self.assertTrue((forward_targets(np.ones(20), 4)[-6:] == -1).all())

    def test_rolling_excludes_reference_day(self):
        x = np.zeros(100)
        x[90] = 10
        self.assertEqual(rolling_past(x, 90)[90], 0)
        self.assertEqual(rolling_past(x, 90)[91], 10)
        self.assertEqual(rolling_past(x, 90, True)[90], 0)

    def test_future_changes_cannot_change_features(self):
        a = fixture()
        b = a.copy()
        b.loc[150:, "magnitude"] = 6.0
        da, db = build_daily(a), build_daily(b)
        for task in ["regional", "spatial"]:
            xa, *_ = make_features(da, task)
            xb, *_ = make_features(db, task)
            np.testing.assert_array_equal(xa[:151], xb[:151])

    def test_grid_boundaries_and_channel_consistency(self):
        self.assertEqual(GRID.shape, (15, 27))
        a, b = GRID.edges
        self.assertAlmostEqual(a[-1], 42.0)
        self.assertAlmostEqual(b[-1], 31.4)
        _, _, valid = GRID.indices([38.99, 39.0, 42.0, 40.0], [28.0, 26.0, 28.0, 31.4])
        self.assertEqual(valid.tolist(), [False, True, False, False])
        f = fixture()
        f.loc[100, "latitude"] = 38.99
        d = build_daily(f)
        self.assertTrue((d["grid"][100] == 0).all())

    def test_suspect_month_windows_are_removed(self):
        f = fixture(365)
        f = f[~f.date.dt.month.eq(5)]
        d = build_daily(f)
        self.assertFalse(d["clean"][d["dates"] == pd.Timestamp("2023-06-01")].item())
        self.assertTrue(d["clean"][d["dates"] == pd.Timestamp("2023-12-01")].item())

    def test_labels_cannot_cross_split_boundaries(self):
        dates = pd.date_range("2004-01-01", "2025-12-31")
        m = split_masks(dates, np.ones(len(dates), bool))
        for a, b in [
            ("train", "validation"),
            ("refit", "calibration"),
            ("calibration", "threshold"),
            ("threshold", "test"),
        ]:
            self.assertLess(dates[m[a]][-1] + pd.Timedelta(days=6), dates[m[b]][0])

    def test_invalid_catalog_is_rejected(self):
        f = fixture()
        f.loc[4, "magnitude"] = np.nan
        with self.assertRaises(ValueError):
            validate_catalog(f)

    def test_duplicate_events_are_removed(self):
        f = fixture()
        self.assertEqual(len(validate_catalog(pd.concat([f, f]))), len(f))

    def test_mixed_iso_fractional_timestamps(self):
        f = fixture(2)
        f["date"] = ["2023-01-01T01:02:03.250", "2023-01-02T01:02:03"]
        self.assertEqual(len(validate_catalog(f)), 2)

    def test_prediction_rejects_unobserved_future(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            predict_experiment("/nonexistent", "2026-09-06", "2026-01-01")


class EvaluationTests(unittest.TestCase):
    def test_threshold_uses_supplied_validation_labels(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertEqual(choose_threshold(y, p), 0.3)
        with self.assertRaises(ValueError):
            choose_threshold(np.zeros(4), p)

    def test_scores_reject_unknown_targets(self):
        with self.assertRaises(ValueError):
            scores(np.array([0, -1]), np.array([0.2, 0.5]), 0.3)

    def test_alarm_budget_is_enforced_on_validation_only(self):
        y = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 1])
        p = np.arange(10) / 10
        threshold = choose_threshold(y, p, max_alarm_fraction=0.2)
        self.assertLessEqual(float((p >= threshold).mean()), 0.2)
        threshold = choose_threshold(y, np.full(10, 0.5), max_alarm_fraction=0.2)
        self.assertEqual(float((np.full(10, 0.5) >= threshold).mean()), 0.0)

    def test_paired_identical_models_have_zero_interval(self):
        y = np.tile([0, 1], 50)
        p = y * 0.8 + 0.1
        result = paired_block_interval(y, p, p, 0.5, 0.5, repeats=30)
        self.assertEqual(result["f1_difference_95pct"], [0.0, 0.0])
        self.assertEqual(result["brier_difference_95pct"], [0.0, 0.0])


class SourceTests(unittest.TestCase):
    def test_capped_response_is_split_and_coverage_is_recorded(self):
        first = {
            "date": "2026-01-01T12:00:00",
            "latitude": 40.5,
            "longitude": 28.5,
            "magnitude": 2.0,
            "depth": 10.0,
            "eventID": "1",
        }
        second = {**first, "date": "2026-01-02T12:00:00", "eventID": "2"}
        response = Mock()
        response.json.side_effect = [[first] * 5000, [first], [second]]
        session = Mock()
        session.get.return_value = response
        manager = Mock()
        manager.__enter__ = Mock(return_value=session)
        manager.__exit__ = Mock(return_value=False)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.forecasting.afad.requests.Session", return_value=manager),
        ):
            path = fetch_catalog("2026-01-01", "2026-01-03", Path(tmp) / "afad")
            self.assertEqual(len(pd.read_csv(path)), 2)
            self.assertEqual(session.get.call_count, 3)
            import json

            ledger = json.loads((path.parent / "manifest.json").read_text())
            self.assertEqual(ledger["status"], "complete")
            self.assertEqual(ledger["queries"][0]["end_exclusive"], ledger["queries"][1]["start"])
            session.get.side_effect = AssertionError(
                "Complete cached windows must not be downloaded again"
            )
            resumed = fetch_catalog("2026-01-01", "2026-01-03", path.parent, resume=True)
            self.assertEqual(len(pd.read_csv(resumed)), 2)

    def test_failed_source_does_not_create_complete_catalog(self):
        import json

        import requests

        session = Mock()
        session.get.side_effect = requests.ConnectionError("offline")
        manager = Mock()
        manager.__enter__ = Mock(return_value=session)
        manager.__exit__ = Mock(return_value=False)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("src.forecasting.afad.requests.Session", return_value=manager),
            patch("src.forecasting.afad.time.sleep"),
        ):
            out = Path(tmp) / "afad"
            with self.assertRaises(requests.ConnectionError):
                fetch_catalog("2026-01-01", "2026-01-03", out)
            self.assertEqual(session.get.call_count, 3)
            self.assertFalse((out / "catalog.csv").exists())
            self.assertEqual(json.loads((out / "manifest.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
