"""python export_onnx.py — экспорт сохранённой сети, проверка и замер CPU-инференса."""
import json
import platform
import time
import joblib
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from data import ROOT, DB, FEATURES, read_table, split_with_calibration
from model import RepairNet, predict_hours
from onnx_inference import RESULTS, sha256


class HoursModel(nn.Module):
    """В граф включены обратное масштабирование цели и ограничение положительности."""
    def __init__(self, network, mean, scale):
        super().__init__()
        self.network = network
        self.mean, self.scale = mean, scale

    def forward(self, features):
        return torch.clamp(self.network(features) * self.scale + self.mean, min=0.1)


def export_model():
    torch.set_num_threads(1)
    meta = json.loads((RESULTS / "experiment.json").read_text())
    state = json.loads((RESULTS / "uncertainty.json").read_text())
    config = json.loads((ROOT / "configs/train.json").read_text())
    if meta["config"] != config or sha256(DB) != meta["database_sha256"]:
        raise ValueError("База или настройки изменились. Сначала выполните python app.py --train")
    name = meta["selected_neural"]
    checkpoint_path = RESULTS / f"{name}.pt"
    prep_path = RESULTS / "preprocessor.joblib"
    if state["model"] != name or state["checkpoint_sha256"] != sha256(checkpoint_path) or state["preprocessor_sha256"] != sha256(prep_path):
        raise ValueError("Калибровка не соответствует сохранённым весам и признакам")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    network = RepairNet(checkpoint["input_size"], checkpoint["layers"], checkpoint["dropout"])
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()
    model = HoursModel(network, checkpoint["target_mean"], checkpoint["target_scale"]).eval()
    prep = joblib.load(prep_path)
    jobs = read_table("repair_jobs")
    xjobs = prep.transform(jobs[FEATURES]).astype(np.float32)
    parts = split_with_calibration(read_table("repair_history"),
                                   config["quality"]["calibration_fraction_of_validation"])
    temporary = RESULTS / "model.pending.onnx"
    output = RESULTS / "model.onnx"
    try:
        torch.onnx.export(model, torch.from_numpy(xjobs[:1]), str(temporary), opset_version=17,
            input_names=["features"], output_names=["hours"],
            dynamic_axes={"features": {0: "batch"}, "hours": {0: "batch"}}, dynamo=False)
        onnx.checker.check_model(str(temporary))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(temporary), options, providers=["CPUExecutionProvider"])
        samples = [("new_jobs_batch_1", xjobs[:1]), ("new_jobs_batch_4", xjobs[:4]),
                   ("new_jobs_batch_8", xjobs)]
        samples.extend((label, prep.transform(frame[FEATURES]).astype(np.float32))
                       for label, frame in zip(["train", "validation", "calibration", "test"], parts))
        checks = []
        for label, features in samples:
            # Сверяем именно часы существующей функции PyTorch, а не только выход обёртки.
            reference = predict_hours(network, features, checkpoint["target_mean"], checkpoint["target_scale"])
            actual = session.run(["hours"], {"features": features})[0]
            maximum = float(np.max(np.abs(actual - reference)))
            if actual.shape != reference.shape or not np.isfinite(actual).all() or maximum > 1e-4:
                raise ValueError(f"ONNX не совпал с PyTorch на {label}: max_abs_diff={maximum}")
            checks.append({"sample": label, "rows": len(features), "max_abs_difference_hours": maximum})
        for _ in range(30):
            session.run(["hours"], {"features": xjobs[:1]})
        durations = []
        for _ in range(300):
            start = time.perf_counter_ns()
            session.run(["hours"], {"features": xjobs[:1]})
            durations.append((time.perf_counter_ns() - start) / 1e6)
        latency = {f"p{q}_ms": float(np.percentile(durations, q)) for q in [50, 95, 99]}
        graph = onnx.load(str(temporary))
        card = {"format": "ONNX", "model": name, "opset": 17, "dynamic_batch": True,
            "input": {"name": "features", "dtype": "float32", "shape": ["batch", checkpoint["input_size"]]},
            "output": {"name": "hours", "dtype": "float32", "shape": ["batch"], "unit": "hours"},
            "raw_features": FEATURES, "preprocessing": "preprocessor.joblib, fitted only on Train",
            "target_postprocessing": "Included in ONNX: inverse scale and clip(min=0.1 hours)",
            "layers": checkpoint["layers"], "parameters": checkpoint["parameters"],
            "equivalence_passed": True, "absolute_tolerance_hours": 1e-4,
            "max_abs_difference_hours": max(c["max_abs_difference_hours"] for c in checks),
            "equivalence_checks": checks, "model_size_bytes": temporary.stat().st_size,
            "onnx_sha256": sha256(temporary), "checkpoint_sha256": sha256(checkpoint_path),
            "preprocessor_sha256": sha256(prep_path), "uncertainty_sha256": sha256(RESULTS / "uncertainty.json"),
            "cpu_latency_batch_1": latency, "benchmark_runs": 300, "warmup_runs": 30,
            "latency_scope": "ONNX Runtime session.run only; excludes preprocessing, calibration and HTTP",
            "provider": "CPUExecutionProvider", "platform": platform.platform(),
            "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                         "onnx": onnx.__version__, "onnxruntime": ort.__version__},
            "data_scope": "Educational generated repair records; not verified depot records",
            "limitations": ["No production validation", "Empirical grouped risk is not an individual guarantee",
                            "Preliminary greedy schedule does not prove global optimality"],
            "test_metrics": json.loads((RESULTS / "quality_summary.json").read_text())}
        if graph.opset_import[0].version != 17:
            raise ValueError("Неправильная версия opset")
        temporary.replace(output)
        for filename in ["model_card.json", "export_report.json"]:
            (RESULTS / filename).write_text(json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False))
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Модель: {name}; ONNX opset 17; размер {card['model_size_bytes'] / 1024:.1f} КБ.")
    print(f"PyTorch / ONNX: максимальная разница {card['max_abs_difference_hours']:.8f} ч (допуск 0.0001 ч).")
    for check in checks:
        print(f"  {check['sample']}: {check['rows']} записей, разница {check['max_abs_difference_hours']:.8f} ч")
    print(f"CPU, 1 заявка, только модель: p50={latency['p50_ms']:.4f} мс; p95={latency['p95_ms']:.4f} мс; p99={latency['p99_ms']:.4f} мс.")
    print("Сохранены results/model.onnx, model_card.json и export_report.json.")
    return card


if __name__ == "__main__":
    export_model()
