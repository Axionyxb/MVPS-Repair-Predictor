"""Проверки настоящего ONNX-инференса, HTTP-входов и расписания."""
import copy
import json
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from data import ROOT, read_table
from onnx_inference import RESULTS, OnnxPredictor
from web_app import RepairRequest, create_app, already_running, main


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = TestClient(create_app())
        cls.client = cls.context.__enter__()
        cls.jobs = cls.client.get("/jobs").json()["jobs"]

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def test_model_ready_and_explicit_onnx_runtime(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["runtime"], "ONNX Runtime")
        info = self.client.get("/model-info").json()
        self.assertEqual(info["opset"], 17)
        self.assertEqual(info["input"]["shape"][0], "batch")
        self.assertEqual(info["output"]["unit"], "hours")

    def test_eight_individual_http_predictions_match_saved_pytorch_hours_and_risk(self):
        saved = pd.read_csv(RESULTS / "inference_8.csv")
        self.assertEqual(len(self.jobs), 8)
        for i, payload in enumerate(self.jobs):
            with self.subTest(train=payload["train_id"]):
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["runtime"], "ONNX Runtime")
                self.assertAlmostEqual(result["predicted_hours"], saved.predicted_hours.iloc[i], delta=1e-4)
                self.assertAlmostEqual(result["risk_exceed_threshold"], saved.risk_exceed_threshold.iloc[i], places=14)
                self.assertEqual(result["calibration_count"], saved.calibration_count.iloc[i])
                self.assertLessEqual(result["lower_hours"], result["predicted_hours"])
                self.assertGreaterEqual(result["upper_hours"], result["predicted_hours"])

    def test_dynamic_batch_1_4_8_and_preserved_feature_preparation(self):
        predictor = OnnxPredictor()
        jobs = read_table("repair_jobs")
        expected = pd.read_csv(RESULTS / "inference_8.csv").predicted_hours.to_numpy()
        for n in [1, 4, 8]:
            result = predictor.predict(jobs.iloc[:n])
            np.testing.assert_allclose(result, expected[:n], atol=1e-4, rtol=0)
        prepared = RepairRequest(**self.jobs[0]).frame()
        np.testing.assert_allclose(prepared[["month_sin", "month_cos"]], jobs[["month_sin", "month_cos"]].iloc[:1])

    def test_invalid_inputs_are_rejected_without_prediction(self):
        cases = [("mileage_km", -1), ("age_years", -1), ("days_since_repair", -2),
                 ("car_count", 0), ("car_count", 6.5), ("series", "НЕИЗВЕСТНАЯ"),
                 ("repair_type", "НОВЫЙ"), ("start_date", "не дата"),
                 ("train_id", "<script>alert(1)</script>"), ("hours", 1)]
        for key, value in cases:
            with self.subTest(field=key, value=value):
                body = copy.deepcopy(self.jobs[0])
                body[key] = value
                self.assertEqual(self.client.post("/predict", json=body).status_code, 422)
        body = copy.deepcopy(self.jobs[0])
        del body["mileage_km"]
        self.assertEqual(self.client.post("/predict", json=body).status_code, 422)
        self.assertEqual(self.client.post("/predict", content='{bad', headers={"Content-Type": "application/json"}).status_code, 422)

    def test_nonfinite_numbers_return_validation_error_instead_of_server_error(self):
        for value in [float("nan"), float("inf"), -float("inf")]:
            body = copy.deepcopy(self.jobs[0])
            body["age_years"] = value
            response = self.client.post("/predict", content=json.dumps(body),
                                        headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422)
            self.assertIn("age_years", response.json()["detail"][0]["loc"])

    def test_schedule_respects_arrival_position_and_train_occupancy(self):
        response = self.client.post("/schedule")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["count"], 8)
        self.assertEqual(result["positions"], 2)
        rows = result["jobs"]
        for row, job in zip(rows, self.jobs):
            start, end = pd.Timestamp(row["start"]), pd.Timestamp(row["end"])
            self.assertGreaterEqual(start, pd.Timestamp(job["start_date"]))
            self.assertAlmostEqual((end - start).total_seconds() / 3600, row["predicted_hours"], places=6)
        for field in ["position", "train_id"]:
            for value in {r[field] for r in rows}:
                group = sorted((r for r in rows if r[field] == value), key=lambda r: r["start"])
                for first, second in zip(group, group[1:]):
                    self.assertLessEqual(first["end"], second["start"])

    def test_missing_export_does_not_fall_back_to_pytorch(self):
        def absent():
            raise FileNotFoundError("Нет экспорта")
        with TestClient(create_app(absent)) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/health").status_code, 503)
            response = client.post("/predict", json=self.jobs[0])
            self.assertEqual(response.status_code, 503)
            self.assertIn("export_onnx.py", response.json()["detail"])

    def test_modified_model_is_rejected_before_execution(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            model_name = json.loads((RESULTS / "model_card.json").read_text())["model"]
            for filename in ["model_card.json", "experiment.json", "uncertainty.json", "model.onnx",
                             "preprocessor.joblib", f"{model_name}.pt"]:
                shutil.copy2(RESULTS / filename, directory / filename)
            with (directory / "model.onnx").open("ab") as model:
                model.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "model.onnx"):
                OnnxPredictor(directory)

    def test_web_runtime_does_not_import_pytorch(self):
        code = "import sys; import web_app; from data import read_table; from onnx_inference import OnnxPredictor; OnnxPredictor().predict(read_table('repair_jobs')); assert 'torch' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, timeout=30)

    def test_second_launch_reuses_app_and_does_not_bind_again(self):
        schema = {"info": {"title": "Прогноз ремонта МВПС"},
                  "paths": {"/predict": {}, "/schedule": {}, "/model-info": {}}}
        with patch("web_app.urlopen", return_value=io.BytesIO(json.dumps(schema).encode())), \
             patch("uvicorn.run") as run, patch("builtins.print") as output:
            main([])
        run.assert_not_called()
        self.assertIn("http://127.0.0.1:8000", output.call_args_list[0].args[0])

    def test_normal_launch_still_starts_local_app_when_not_running(self):
        with patch("web_app.urlopen", side_effect=ConnectionRefusedError), patch("uvicorn.run") as run:
            main([])
        self.assertEqual(run.call_args.kwargs, {"host": "127.0.0.1", "port": 8000})

    def test_other_web_service_is_not_mistaken_for_our_app(self):
        schema = {"info": {"title": "Другой сервис"}, "paths": {"/predict": {}}}
        with patch("web_app.urlopen", return_value=io.BytesIO(json.dumps(schema).encode())):
            self.assertFalse(already_running(8000))


if __name__ == "__main__":
    unittest.main()
