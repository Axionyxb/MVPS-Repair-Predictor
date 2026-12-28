"""Загрузка проверенного ONNX-экспорта. PyTorch для инференса не используется."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import onnxruntime as ort
from data import ROOT, DB, FEATURES
from uncertainty import predict_uncertainty

RESULTS = ROOT / "results"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OnnxPredictor:
    def __init__(self, directory=RESULTS):
        directory = Path(directory)
        self.card = json.loads((directory / "model_card.json").read_text())
        if self.card.get("format") != "ONNX" or not self.card.get("equivalence_passed"):
            raise ValueError("Экспорт ONNX не прошёл проверку; выполните python export_onnx.py")
        self.metadata = json.loads((directory / "experiment.json").read_text())
        self.uncertainty = json.loads((directory / "uncertainty.json").read_text())
        config = json.loads((ROOT / "configs/train.json").read_text())
        if self.metadata["config"] != config or sha256(DB) != self.metadata["database_sha256"]:
            raise ValueError("База или настройки изменились: повторите обучение и экспорт ONNX")
        if self.card["model"] != self.metadata["selected_neural"] or self.uncertainty["model"] != self.card["model"]:
            raise ValueError("Модель и калибровка относятся к разным экспериментам")
        artifacts = {"model.onnx": self.card["onnx_sha256"],
                     "preprocessor.joblib": self.card["preprocessor_sha256"],
                     "uncertainty.json": self.card["uncertainty_sha256"],
                     f"{self.card['model']}.pt": self.card["checkpoint_sha256"]}
        for filename, digest in artifacts.items():
            if sha256(directory / filename) != digest:
                raise ValueError(f"Изменён файл {filename}: повторите python export_onnx.py")
        self.preprocessor = joblib.load(directory / "preprocessor.joblib")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / "model.onnx"), options,
                                           providers=["CPUExecutionProvider"])
        self.quality = json.loads((directory / "quality_summary.json").read_text())

    def predict(self, frame):
        if len(frame) == 0:
            raise ValueError("Нет заявок для расчёта")
        features = self.preprocessor.transform(frame[FEATURES]).astype(np.float32)
        if not np.isfinite(features).all():
            raise ValueError("Признаки должны быть конечными числами")
        hours = self.session.run(["hours"], {"features": features})[0]
        if hours.shape != (len(frame),) or not np.isfinite(hours).all() or (hours <= 0).any():
            raise ValueError("Модель вернула некорректную длительность")
        return hours

    def predict_with_uncertainty(self, frame):
        return predict_uncertainty(frame, self.predict(frame), self.uncertainty)
