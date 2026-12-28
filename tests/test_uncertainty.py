"""Проверки смысла вероятностей, границ выборок и ограничений расписания."""
import copy
import math
import unittest
import numpy as np
import pandas as pd
from data import read_table, split_with_calibration
from train import metrics
from uncertainty import conformal_quantile, wilson_interval, fit_uncertainty, predict_uncertainty
from app import make_schedule


class UncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.config = {"min_group_size": 20, "interval_coverage": .9,
            "risk_error_hours": 6., "minimum_tolerance_hours": 2., "relative_tolerance": .2}
        self.calibration = pd.DataFrame({"id": range(40), "repair_type": ["ТО-2"] * 40,
            "series": ["ЭД4М"] * 40, "hours": [10.] * 20 + [20.] * 20})
        self.state = fit_uncertainty(self.calibration, np.full(40, 10.), self.config, "fixture")

    def test_metrics_have_known_values_and_no_signed_cancellation(self):
        result = metrics([50, 30, 40], [52, 34, 46])
        self.assertAlmostEqual(result["MAE"], 4.)
        self.assertAlmostEqual(result["RMSE"], math.sqrt(56 / 3))
        self.assertEqual(metrics([10, 10], [0, 20])["MAE"], 10.)

    def test_finite_sample_quantile_uses_rank_not_interpolation(self):
        self.assertEqual(conformal_quantile(np.arange(1, 10), .9), 9.)
        self.assertTrue(math.isinf(conformal_quantile([1.], .9)))
        with self.assertRaises(ValueError):
            conformal_quantile([-1.], .9)

    def test_risk_is_strict_exceedance_with_prediction_specific_scale(self):
        jobs = pd.DataFrame({"repair_type": ["ТО-2", "ТО-2"], "series": ["ЭД4М", "ЭД4М"]})
        result = predict_uncertainty(jobs, [6., 12.], self.state)
        # При прогнозе 6 ошибка ровно 6 не считается превышением; при 12 половина >6.
        self.assertEqual(result.risk_exceed_threshold.tolist(), [0., .5])
        self.assertEqual(result.calibration_count.tolist(), [40, 40])
        self.assertTrue((result.lower_hours <= result.predicted_hours).all())
        self.assertTrue((result.upper_hours >= result.predicted_hours).all())

    def test_new_jobs_truth_is_not_used_for_risk(self):
        jobs = pd.DataFrame({"repair_type": ["ТО-2"], "series": ["ЭД4М"], "hours": [1.]})
        first = predict_uncertainty(jobs, [12.], self.state)
        jobs["hours"] = 1e9
        pd.testing.assert_frame_equal(first, predict_uncertainty(jobs, [12.], self.state))

    def test_unseen_group_falls_back_to_global_calibration(self):
        jobs = pd.DataFrame({"repair_type": ["НОВЫЙ"], "series": ["НОВАЯ"]})
        result = predict_uncertainty(jobs, [12.], self.state)
        self.assertEqual(result.calibration_group.iloc[0], "all")

    def test_wilson_limits_contain_frequency_even_at_zero_and_one(self):
        for hits in [0, 1, 20, 39, 40]:
            low, high = wilson_interval(hits, 40)
            self.assertLessEqual(low, hits / 40)
            self.assertGreaterEqual(high, hits / 40)
            self.assertGreaterEqual(low, 0.)
            self.assertLessEqual(high, 1.)
        self.assertGreater(wilson_interval(0, 40)[1], 0.)

    def test_invalid_predictions_and_too_small_calibration_rejected(self):
        jobs = pd.DataFrame({"repair_type": ["ТО-2"], "series": ["ЭД4М"]})
        for prediction in [[0.], [float("nan")], []]:
            with self.assertRaises(ValueError):
                predict_uncertainty(jobs, prediction, self.state)
        cfg = copy.deepcopy(self.config)
        cfg["interval_coverage"] = .9999
        with self.assertRaises(ValueError):
            fit_uncertainty(self.calibration, np.full(40, 10.), cfg, "fixture")

    def test_four_splits_are_disjoint_and_chronological(self):
        history = read_table("repair_history")
        parts = split_with_calibration(history)
        self.assertEqual([len(x) for x in parts], [4224, 599, 292, 885])
        ids = [set(x.id) for x in parts]
        for i in range(len(parts) - 1):
            self.assertLess(parts[i].start_date.max(), parts[i + 1].start_date.min())
        self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))
        self.assertEqual(set.union(*ids), set(history.id))
        changed = history.copy()
        changed.loc[changed.id.isin(ids[2] | ids[3]), "hours"] = 1e9
        for original, again in zip(parts[:2], split_with_calibration(changed)[:2]):
            pd.testing.assert_frame_equal(original, again)

    def test_schedule_has_no_position_or_train_overlaps(self):
        jobs = pd.DataFrame({"train_id": ["A", "A", "B"], "repair_type": ["ТО-2"] * 3,
            "start_date": pd.to_datetime(["2026-12-01"] * 3)})
        schedule = make_schedule(jobs, [10., 4., 8.])
        for key in ["Позиция", "Поезд"]:
            for _, group in schedule.groupby(key):
                group = group.sort_values("Начало")
                self.assertTrue((group["Начало"].iloc[1:].to_numpy() >= group["Конец"].iloc[:-1].to_numpy()).all())
        with self.assertRaises(ValueError):
            make_schedule(jobs, [1.])


if __name__ == "__main__":
    unittest.main()
