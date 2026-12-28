"""Проверки математики объяснений и анализа фактов исторического Test."""
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from data import read_table, split_with_calibration
from onnx_inference import OnnxPredictor
from quality_analysis import ASSETS, DIRECTORY, exact_shapley, fingerprint, get_report
from web_app import create_app


class ShapleyTests(unittest.TestCase):
    def test_linear_contributions_match_analytic_values_with_grouped_features(self):
        background = np.array([[0., 2., 3., 4.], [2., 4., 1., 6.]])
        weights = np.array([3., -2., 5., 0.])
        sample = np.array([4., 1., 5., 100.])
        predict = lambda x: 7 + x @ weights
        base, values, prediction = exact_shapley(predict, background, sample, [[0], [1, 2], [3]])
        expected = (sample - background.mean(axis=0)) * weights
        np.testing.assert_allclose(values, [expected[0], expected[1:3].sum(), 0])
        self.assertAlmostEqual(base, predict(background).mean())
        self.assertAlmostEqual(base + values.sum(), prediction)
        self.assertAlmostEqual(prediction, predict(sample))

    def test_interaction_is_shared_and_dummy_feature_has_no_contribution(self):
        predict = lambda x: x[:, 0] * x[:, 1]
        base, values, prediction = exact_shapley(predict, np.zeros((2, 3)), np.array([2., 3., 10.]), [[0], [1], [2]])
        np.testing.assert_allclose(values, [3, 3, 0])
        self.assertEqual(base, 0)
        self.assertEqual(prediction, 6)
        with self.assertRaises(ValueError):
            exact_shapley(predict, np.zeros((2, 3)), np.ones(3), [[0], [0, 1, 2]])


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(create_app())
        cls.client = cls.context.__enter__()
        response = cls.client.get("/analysis")
        if response.status_code != 200:
            raise AssertionError(response.text)
        cls.report = response.json()
        cls.predictor = OnnxPredictor()
        cls.train, _, _, cls.test = split_with_calibration(read_table("repair_history"),
            cls.predictor.metadata["config"]["quality"]["calibration_fraction_of_validation"])

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_metrics_and_worst_cases_use_all_test_facts_and_current_predictions(self):
        report = self.report
        predicted = self.predictor.predict(self.test).astype(float)
        errors = abs(self.test.hours.to_numpy() - predicted)
        self.assertEqual(report["overall"]["count"], len(self.test))
        self.assertAlmostEqual(report["overall"]["mae"], errors.mean())
        self.assertAlmostEqual(report["overall"]["rmse"], np.sqrt((errors**2).mean()))
        self.assertEqual(report["threshold_exceeded_count"], int((errors > 6).sum()))
        self.assertEqual(sum(group["count"] for group in report["groups"]), len(self.test))
        ranked = self.test.assign(error=errors).sort_values(["error", "id"], ascending=[False, True]).head(12)
        self.assertEqual([case["id"] for case in report["cases"]], ranked.id.tolist())
        for case in report["cases"]:
            source = self.test.loc[self.test.id == case["id"]].iloc[0]
            self.assertEqual(case["actual_hours"], source.hours)
            self.assertAlmostEqual(case["absolute_error"], abs(case["actual_hours"] - case["predicted_hours"]))
            self.assertAlmostEqual(case["relative_error_percent"], case["absolute_error"] / case["predicted_hours"] * 100)
            self.assertEqual(case["interval_hit"], case["lower_hours"] <= case["actual_hours"] <= case["upper_hours"])

    def test_shap_background_only_train_and_local_values_reconstruct_forecast(self):
        report = self.report
        self.assertTrue(set(report["shap"]["background_ids"]).issubset(set(self.train.id)))
        self.assertTrue(set(report["shap"]["global_ids"]).issubset(set(self.test.id)))
        self.assertEqual(len(set(report["shap"]["background_ids"])), 32)
        self.assertEqual(len(set(report["shap"]["global_ids"])), 64)
        self.assertEqual(report["shap"]["coalitions"], 128)
        self.assertLess(report["shap"]["max_additivity_error_hours"], 1e-4)
        for case in report["cases"]:
            local = case["shap"]
            self.assertEqual(len(local["contributions"]), 7)
            self.assertAlmostEqual(local["base_hours"] + sum(value["hours"] for value in local["contributions"]),
                                   case["predicted_hours"], delta=1e-4)

    def test_report_assets_csv_and_unknown_filename(self):
        for name in ASSETS:
            response = self.client.get("/analysis/files/" + name)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.content.startswith(b"\x89PNG"))
        response = self.client.get("/analysis/files/error_cases.csv")
        self.assertEqual(response.status_code, 200)
        self.assertIn("attachment", response.headers["content-disposition"])
        cases = pd.read_csv(DIRECTORY / "error_cases.csv")
        self.assertEqual(len(cases), 12)
        self.assertEqual(self.client.get("/analysis/files/model.onnx").status_code, 404)

    def test_missing_model_returns_503_for_analysis_too(self):
        def absent():
            raise FileNotFoundError("Нет модели")
        with TestClient(create_app(absent)) as client:
            self.assertEqual(client.get("/analysis").status_code, 503)

    def test_stale_report_is_not_reused_for_another_fingerprint(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            report = dict(self.report, fingerprint="old-model")
            (directory / "report.json").write_text(json.dumps(report))
            # Не даём тесту запускать повторный расчёт: проверяем, что он действительно потребовался.
            with patch("quality_analysis.build_report", side_effect=ValueError("rebuild-required")):
                with self.assertRaisesRegex(ValueError, "rebuild-required"):
                    get_report(self.predictor, directory)
        self.assertEqual(self.report["fingerprint"], fingerprint(self.predictor))


if __name__ == "__main__":
    unittest.main()
