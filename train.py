"""Три эксперимента. Выбор модели только по Validation; Test — итоговая оценка."""
import copy
import hashlib
import json
import platform
import random
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from data import ROOT, DB, FEATURES, read_table, split_with_calibration, preprocessor
from model import RepairNet, predict_hours
from uncertainty import fit_uncertainty, evaluate_uncertainty

RESULTS = ROOT / "results"


def metrics(actual, predicted):
    error = np.asarray(actual) - np.asarray(predicted)
    return {"MAE": float(np.abs(error).mean()), "RMSE": float(np.sqrt((error**2).mean()))}


def train_network(config, common, xtrain, ytrain, xval, yval, mean, scale):
    torch.manual_seed(common["seed"])
    model = RepairNet(xtrain.shape[1], config["layers"], config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=common["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    loss_fn = nn.MSELoss()
    tx = torch.tensor(xtrain, dtype=torch.float32)
    ty = torch.tensor((ytrain - mean) / scale, dtype=torch.float32)
    vx = torch.tensor(xval, dtype=torch.float32)
    vy = torch.tensor((yval - mean) / scale, dtype=torch.float32)
    best_mae, best_epoch, stale = float("inf"), 0, 0
    best_state, logs = None, []
    for epoch in range(1, common["epochs"] + 1):
        model.train()
        for indices in torch.randperm(len(tx)).split(common["batch_size"]):
            optimizer.zero_grad()
            loss = loss_fn(model(tx[indices]), ty[indices])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = float(loss_fn(model(tx), ty))
            val_loss = float(loss_fn(model(vx), vy))
        val_scores = metrics(yval, predict_hours(model, xval, mean, scale))
        train_scores = metrics(ytrain, predict_hours(model, xtrain, mean, scale))
        logs.append({"model": config["name"], "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "train_MAE": train_scores["MAE"], "val_MAE": val_scores["MAE"],
            "val_RMSE": val_scores["RMSE"], "learning_rate": optimizer.param_groups[0]["lr"]})
        scheduler.step(val_scores["MAE"])
        # Сохраняем действительно минимальную MAE; min_delta определяет терпение.
        improvement = best_mae - val_scores["MAE"]
        if improvement > 0:
            best_mae, best_epoch = val_scores["MAE"], epoch
            best_state = copy.deepcopy(model.state_dict())
        stale = 0 if improvement > common["min_delta_hours"] else stale + 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"{config['name']} | эпоха {epoch} | train MAE {train_scores['MAE']:.2f} | val MAE {val_scores['MAE']:.2f}", flush=True)
        if stale >= common["patience"]:
            break
    reason = "early_stopping" if stale >= common["patience"] else "max_epochs"
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "input_size": xtrain.shape[1], "layers": config["layers"],
        "dropout": config["dropout"], "target_mean": mean, "target_scale": scale,
        "best_epoch": best_epoch, "stop_epoch": epoch, "stop_reason": reason,
        "parameters": sum(p.numel() for p in model.parameters())}, RESULTS / f"{config['name']}.pt")
    print(f"{config['name']}: остановка {epoch}, лучшая эпоха {best_epoch}, причина {reason}.", flush=True)
    return model, logs, best_epoch, epoch, reason


def run_experiments():
    RESULTS.mkdir(exist_ok=True)
    config = json.loads((ROOT / "configs/train.json").read_text())
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    df = read_table("repair_history")
    if len(df) < 100:
        raise ValueError("Сначала создайте расширенную базу: python data.py")
    if df.duplicated(["train_id", "start_date"]).any() or (df.hours <= 0).any():
        raise ValueError("Дубликаты событий или неположительная длительность")
    quality = config["quality"]
    train, val, calibration, test = split_with_calibration(df, quality["calibration_fraction_of_validation"])
    prep = preprocessor()
    xt = prep.fit_transform(train[FEATURES]).astype("float32")
    xv = prep.transform(val[FEATURES]).astype("float32")
    xc = prep.transform(calibration[FEATURES]).astype("float32")
    xe = prep.transform(test[FEATURES]).astype("float32")
    yt, yv, ye = [s.hours.to_numpy(dtype="float32") for s in (train, val, test)]
    mean, scale = float(yt.mean()), float(yt.std())
    print(f"История: {len(df)}. Train {len(train)}, Validation {len(val)}, "
          f"Calibration {len(calibration)}, Test {len(test)}.", flush=True)
    print(f"Предварительная цель: Test MAE <= {quality['target_mae_hours']:g} ч. "
          "Порог пока не согласован с заказчиком.", flush=True)
    # Масштабы входов и цели оцениваются исключительно по Train.
    baseline = TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=tuple(config["baseline_layers"]), solver="lbfgs",
            max_iter=config["baseline_max_iter"], random_state=config["seed"]), transformer=StandardScaler())
    print("Обучение baseline MLPRegressor (16, 8)...", flush=True)
    with threadpool_limits(limits=1):
        baseline.fit(xt, yt)
    joblib.dump(baseline, RESULTS / "baseline.joblib")
    predictions = {"baseline": (baseline.predict(xv).clip(0.1), baseline.predict(xc).clip(0.1),
                                baseline.predict(xe).clip(0.1))}
    details = {"baseline": {"best_epoch": None, "stop_epoch": int(baseline.regressor_.n_iter_),
                             "stop_reason": "max_iterations" if baseline.regressor_.n_iter_ >= config["baseline_max_iter"] else "solver_convergence"}}
    history = []
    for experiment in config["models"]:
        net, logs, best_epoch, stop_epoch, reason = train_network(experiment, config, xt, yt, xv, yv, mean, scale)
        history.extend(logs)
        predictions[experiment["name"]] = (predict_hours(net, xv, mean, scale),
            predict_hours(net, xc, mean, scale), predict_hours(net, xe, mean, scale))
        details[experiment["name"]] = {"best_epoch": best_epoch, "stop_epoch": stop_epoch, "stop_reason": reason}
    # Выбор фиксируется по Validation до отчёта Test; тестовые ошибки не участвуют.
    selected = min(predictions, key=lambda name: metrics(yv, predictions[name][0])["MAE"])
    neural_names = [m["name"] for m in config["models"]]
    selected_neural = min(neural_names, key=lambda name: metrics(yv, predictions[name][0])["MAE"])
    rows, group_rows = [], []
    test_predictions = test[["id", "train_id", "repair_type", "start_date", "hours"]].copy()
    for name, (vp, cp, tp) in predictions.items():
        vm, tm = metrics(yv, vp), metrics(ye, tp)
        rows.append({"model": name, "val_MAE": vm["MAE"], "val_RMSE": vm["RMSE"],
                     "test_MAE": tm["MAE"], "test_RMSE": tm["RMSE"], **details[name]})
        test_predictions[name] = tp
        for repair, group in test.groupby("repair_type"):
            mask = (test.repair_type == repair).to_numpy()
            group_rows.append({"model": name, "repair_type": repair, "count": int(mask.sum()),
                               **metrics(ye[mask], tp[mask])})
    pd.DataFrame(rows).to_csv(RESULTS / "metrics.csv", index=False)
    pd.DataFrame(group_rows).to_csv(RESULTS / "metrics_by_repair.csv", index=False)
    pd.DataFrame(history).to_csv(RESULTS / "training_history.csv", index=False)
    test_predictions.to_csv(RESULTS / "test_predictions.csv", index=False)
    errors = test_predictions.copy()
    errors["absolute_error"] = abs(errors.hours - errors[selected_neural])
    errors.nlargest(10, "absolute_error").to_csv(RESULTS / "largest_errors.csv", index=False)
    joblib.dump(prep, RESULTS / "preprocessor.joblib")
    # Эти ответы не участвовали в градиентах, early stopping или выборе модели.
    calibration_output = calibration[["id", "train_id", "series", "repair_type", "start_date", "hours"]].copy()
    calibration_output["predicted_hours"] = predictions[selected_neural][1]
    calibration_output.to_csv(RESULTS / "calibration_predictions.csv", index=False)
    uncertainty = fit_uncertainty(calibration, predictions[selected_neural][1], quality, selected_neural)
    uncertainty["checkpoint_sha256"] = hashlib.sha256((RESULTS / f"{selected_neural}.pt").read_bytes()).hexdigest()
    uncertainty["preprocessor_sha256"] = hashlib.sha256((RESULTS / "preprocessor.joblib").read_bytes()).hexdigest()
    (RESULTS / "uncertainty.json").write_text(json.dumps(uncertainty, ensure_ascii=False, indent=2, allow_nan=False))
    uncertainty_scores, examples = evaluate_uncertainty(test, predictions[selected_neural][2], uncertainty)
    uncertainty_scores.to_csv(RESULTS / "uncertainty_evaluation.csv", index=False)
    examples.to_csv(RESULTS / "check_8.csv", index=False)
    overall = uncertainty_scores.loc[uncertainty_scores.repair_type == "ALL"].iloc[0]
    quality_summary = {"target_metric": "MAE", "target_mae_hours": quality["target_mae_hours"],
        "target_status": quality["target_status"], "evaluation_status": quality["evaluation_status"],
        "target_defined_after_earlier_test_results": True,
        "model": selected_neural, "test_MAE": float(overall.MAE), "test_RMSE": float(overall.RMSE),
        "target_met": bool(overall.MAE <= quality["target_mae_hours"]),
        "nominal_coverage": quality["interval_coverage"], "observed_test_coverage": float(overall.observed_coverage),
        "risk_event": f"abs(actual_hours - predicted_hours) > {quality['risk_error_hours']:g} hours",
        "mean_predicted_risk": float(overall.mean_predicted_risk), "observed_test_risk": float(overall.observed_risk),
        "risk_brier_score": float(overall.brier_score),
        "interpretation": "Empirical grouped risk, not an exact individual probability. "
            "Nominal conformal coverage requires exchangeability; time drift can break it.",
        "method_source": "https://arxiv.org/abs/2107.07511"}
    (RESULTS / "quality_summary.json").write_text(json.dumps(quality_summary, ensure_ascii=False, indent=2, allow_nan=False))
    splits = {key: {"rows": len(s), "start": str(s.start_date.min().date()), "end": str(s.start_date.max().date())}
              for key, s in zip(["train", "validation", "calibration", "test"], [train, val, calibration, test])}
    # Хэш обнаруживает изменения базы, после которых обучение надо повторить.
    metadata = {"protocol_version": 2, "selected_model": selected, "selected_neural": selected_neural,
        "selection_rule": "minimum validation MAE", "splits": splits, "config": config,
        "database_sha256": hashlib.sha256(DB.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "data_generator": "data.py"}
    (RESULTS / "experiment.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    make_plots(pd.DataFrame(history), pd.DataFrame(rows))
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    print(f"Лучший метод по Validation: {selected}. Для расписания выбрана PyTorch-сеть: {selected_neural}.")
    status = "достигнута" if quality_summary["target_met"] else "не достигнута"
    print(f"Цель MAE <= {quality['target_mae_hours']:g} ч: {status}. "
          f"Покрытие интервалов на Test: {overall.observed_coverage:.1%} "
          f"при заданном {quality['interval_coverage']:.0%}.", flush=True)
    return metadata


def make_plots(history, scores):
    # Сохранение рисунков работает также при запуске без графического экрана.
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2)
    for col, (name, group) in enumerate(history.groupby("model", sort=False)):
        axes[0, col].plot(group.epoch, group.train_loss, label="Train")
        axes[0, col].plot(group.epoch, group.val_loss, label="Validation")
        axes[0, col].set(title=name, ylabel="MSE (scaled target)", xlabel="Epoch")
        axes[1, col].plot(group.epoch, group.train_MAE, label="Train")
        axes[1, col].plot(group.epoch, group.val_MAE, label="Validation")
        axes[1, col].set(ylabel="MAE (hours)", xlabel="Epoch")
        for ax in axes[:, col]:
            ax.legend(); ax.grid(alpha=0.2)
    fig.savefig(RESULTS / "learning_curves.png", dpi=150)
    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(scores))
    ax.bar(x - 0.18, scores.test_MAE, width=0.36, label="MAE")
    ax.bar(x + 0.18, scores.test_RMSE, width=0.36, label="RMSE")
    ax.set_xticks(x, scores.model)
    ax.set(ylabel="Ошибка, часы", title="Три эксперимента на одном тестовом периоде")
    ax.legend()
    fig.savefig(RESULTS / "model_comparison.png", dpi=150)


if __name__ == "__main__":
    run_experiments()
