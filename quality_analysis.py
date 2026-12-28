"""Анализ исторического Test и точные групповые SHAP-вклады ONNX-модели.

Перебираем все 2**7 коалиций. Фон — фиксированные 32 записи только из Train.
Это собственная реализация формулы Шепли, без зависимости от пакета shap.
"""
import hashlib
import json
import math
from pathlib import Path
import tempfile
from threading import Lock

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from data import ROOT, FEATURES, read_table, split_with_calibration
from onnx_inference import RESULTS, OnnxPredictor, sha256

DIRECTORY = RESULTS / "analysis"
VERSION = 1
BACKGROUND_SIZE = 32
GLOBAL_SIZE = 64
CASE_COUNT = 12
LABELS = ["Вид ремонта", "Серия состава", "Пробег", "Возраст состава",
          "Дней после ремонта", "Количество вагонов", "Месяц начала"]
ASSETS = {"actual_predicted.png", "errors_by_repair.png", "shap_global.png"}
LOCK = Lock()


def exact_shapley(predict, background, sample, groups):
    """Interventional SHAP: v(S)=mean(f(x_S, background_~S)), единицы — часы.

    Группы должны составлять непересекающееся разбиение входов. One-hot одной
    категории и sin/cos месяца заменяются вместе, а не независимо.
    """
    background = np.asarray(background)
    sample = np.asarray(sample)
    columns = [column for group in groups for column in group]
    if (background.ndim != 2 or not len(background) or sample.shape != (background.shape[1],)
            or sorted(columns) != list(range(background.shape[1])) or any(not group for group in groups)):
        raise ValueError("Группы должны разбивать все признаки; нужен непустой фон")
    count = len(groups)
    masked = np.tile(background, (2**count, 1))
    for mask in range(2**count):
        block = masked[mask * len(background):(mask + 1) * len(background)]
        for feature, group in enumerate(groups):
            if mask & (1 << feature):
                block[:, group] = sample[group]
    outputs = np.asarray(predict(masked), dtype=float)
    if outputs.shape != (len(masked),) or not np.isfinite(outputs).all():
        raise ValueError("Некорректный результат модели для SHAP")
    values = outputs.reshape(2**count, len(background)).mean(axis=1)
    contributions = np.zeros(count)
    for feature in range(count):
        for mask in range(2**count):
            if not mask & (1 << feature):
                weight = 1 / (count * math.comb(count - 1, mask.bit_count()))
                contributions[feature] += weight * (values[mask | (1 << feature)] - values[mask])
    return float(values[0]), contributions, float(values[-1])


def feature_groups(prep):
    sizes = [len(categories) for categories in prep.named_transformers_["category"].categories_]
    boundaries = np.cumsum([0] + sizes)
    groups = [list(range(int(boundaries[i]), int(boundaries[i + 1]))) for i in range(len(sizes))]
    offset = int(boundaries[-1])
    groups.extend([[offset + i] for i in range(4)])
    groups.append([offset + 4, offset + 5])
    return groups


def fingerprint(predictor):
    source = {"version": VERSION, "module": sha256(Path(__file__)),
              "database": predictor.metadata["database_sha256"],
              "onnx": predictor.card["onnx_sha256"],
              "preprocessor": predictor.card["preprocessor_sha256"],
              "uncertainty": predictor.card["uncertainty_sha256"],
              "config": predictor.metadata["config"], "background_size": BACKGROUND_SIZE,
              "global_size": GLOBAL_SIZE, "case_count": CASE_COUNT}
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def scores(frame):
    error = frame.absolute_error.to_numpy()
    return {"count": len(frame), "mae": float(error.mean()), "rmse": float(np.sqrt((error**2).mean())),
            "mean_signed_error": float(frame.signed_error.mean())}


def save_figure(figure, directory, name):
    figure.savefig(directory / name, dpi=135, facecolor="white")
    figure.clear()


def make_plots(test, groups, importance, directory):
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    for repair, frame in test.groupby("repair_type", sort=True):
        ax.scatter(frame.hours, frame.predicted_hours, s=12, alpha=0.6, label=repair)
    limit = float(max(test.hours.max(), test.predicted_hours.max())) * 1.04
    ax.plot([0, limit], [0, limit], color="#555", linestyle="--", label="Прогноз = факт")
    ax.set(xlabel="Фактическая длительность, ч", ylabel="Прогноз, ч", xlim=(0, limit), ylim=(0, limit))
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    save_figure(fig, directory, "actual_predicted.png")

    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(groups))
    ax.bar(x - 0.18, [row["mae"] for row in groups], width=0.36, label="MAE", color="#286598")
    ax.bar(x + 0.18, [row["rmse"] for row in groups], width=0.36, label="RMSE", color="#b87834")
    ax.set_xticks(x, [f"{row['repair_type']}\nn={row['count']}" for row in groups])
    ax.set(ylabel="Ошибка, ч")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, directory, "errors_by_repair.png")

    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    order = np.argsort(importance)
    ax.barh([LABELS[i] for i in order], importance[order], color="#286598")
    ax.set(xlabel=f"Средний |SHAP|, ч; случайная выборка {GLOBAL_SIZE} ремонтов Test")
    ax.grid(axis="x", alpha=0.2)
    save_figure(fig, directory, "shap_global.png")


def build_report(predictor, directory):
    train, _, _, test = split_with_calibration(read_table("repair_history"),
        predictor.metadata["config"]["quality"]["calibration_fraction_of_validation"])
    test = test.reset_index(drop=True)
    test["predicted_hours"] = predictor.predict(test).astype(float)
    # Положительный знак означает завышение прогноза, отрицательный — занижение.
    test["signed_error"] = test.predicted_hours - test.hours
    test["absolute_error"] = test.signed_error.abs()
    test["relative_error_percent"] = test.absolute_error / test.predicted_hours * 100
    overall = scores(test)
    if abs(overall["mae"] - predictor.quality["test_MAE"]) > 1e-4:
        raise ValueError("Метрики анализа не совпадают с текущей моделью")
    group_rows = [{"repair_type": repair, **scores(frame)} for repair, frame in test.groupby("repair_type")]
    worst = test.sort_values(["absolute_error", "id"], ascending=[False, True]).head(CASE_COUNT).copy()
    background_rows = train.sample(n=min(BACKGROUND_SIZE, len(train)), random_state=42)
    global_rows = test.sample(n=min(GLOBAL_SIZE, len(test)), random_state=42)
    background = predictor.preprocessor.transform(background_rows[FEATURES]).astype(np.float32)
    groups = feature_groups(predictor.preprocessor)
    global_ids = set(global_rows.id)
    explained = pd.concat([global_rows, worst]).drop_duplicates("id")
    encoded = predictor.preprocessor.transform(explained[FEATURES]).astype(np.float32)

    def prepared_predict(matrix):
        return predictor.session.run(["hours"], {"features": matrix.astype(np.float32)})[0]

    shap_rows, local = [], {}
    max_additivity_error = 0.0
    for (_, row), features in zip(explained.iterrows(), encoded):
        base, values, prediction = exact_shapley(prepared_predict, background, features, groups)
        difference = abs(base + values.sum() - float(row.predicted_hours))
        max_additivity_error = max(max_additivity_error, difference)
        if difference > 1e-4:
            raise ValueError("Не выполнена аддитивность SHAP")
        local[int(row.id)] = {"base_hours": base, "prediction_hours": prediction,
                            "contributions": [{"feature": label, "hours": float(value)}
                                              for label, value in zip(LABELS, values)]}
        if row.id in global_ids:
            shap_rows.append(values)
    importance = np.abs(shap_rows).mean(axis=0)
    bands = predictor.predict_with_uncertainty(worst).reset_index(drop=True)
    cases = []
    for index, (_, row) in enumerate(worst.iterrows()):
        same_type = train.loc[train.repair_type == row.repair_type, "hours"]
        lower, upper = same_type.quantile([0.1, 0.9])
        band = bands.iloc[index]
        inside = bool(band.lower_hours <= row.hours <= band.upper_hours)
        direction = "занизила" if row.signed_error < 0 else "завысила"
        typical = (f"Факт выше 90-го процентиля этого вида ремонта на Train ({upper:.1f} ч)."
                   if row.hours > upper else
                   f"Факт ниже 10-го процентиля этого вида ремонта на Train ({lower:.1f} ч)."
                   if row.hours < lower else
                   f"Факт внутри центральных 80% длительностей этого вида ремонта на Train ({lower:.1f}–{upper:.1f} ч).")
        comment = (f"Модель {direction} длительность на {row.absolute_error:.1f} ч. {typical} "
                   + ("Факт попал в расчётный диапазон." if inside else "Факт вышел за расчётный диапазон."))
        cases.append({"id": int(row.id), "train_id": row.train_id, "repair_type": row.repair_type,
            "series": row.series, "date": row.start_date.date().isoformat(),
            "mileage_km": float(row.mileage_km), "age_years": float(row.age_years),
            "days_since_repair": int(row.days_since_repair), "car_count": int(row.car_count),
            "actual_hours": float(row.hours), "predicted_hours": float(row.predicted_hours),
            "absolute_error": float(row.absolute_error), "signed_error": float(row.signed_error),
            "relative_error_percent": float(row.relative_error_percent),
            "lower_hours": float(band.lower_hours), "upper_hours": float(band.upper_hours),
            "interval_hit": inside, "comment": comment, "shap": local[int(row.id)]})
    worst_type = max(group_rows, key=lambda group: group["mae"])
    summary = (f"Наибольшая средняя ошибка — у {worst_type['repair_type']}: "
               f"{worst_type['mae']:.2f} ч по {worst_type['count']} ремонтам. "
               f"Среди {CASE_COUNT} крупнейших промахов {int((worst.repair_type == worst_type['repair_type']).sum())} "
               f"относятся к {worst_type['repair_type']}. Эти случаи показывают слабые места, "
               "но не заменяют оценку по всему Test. Причину конкретного промаха по этим признакам установить нельзя.")
    report = {"fingerprint": fingerprint(predictor), "model": predictor.card["model"],
        "test_period": predictor.metadata["splits"]["test"], "overall": overall,
        "groups": group_rows, "cases": cases, "summary": summary,
        "risk_threshold_hours": predictor.uncertainty["config"]["risk_error_hours"],
        "threshold_exceeded_count": int((test.absolute_error > predictor.uncertainty["config"]["risk_error_hours"]).sum()),
        "shap": {"method": "exact_interventional_grouped_shapley", "feature_count": len(groups),
            "coalitions": 2**len(groups), "background_count": len(background_rows),
            "background_ids": background_rows.id.astype(int).tolist(), "background_split": "train",
            "global_count": len(global_rows), "global_ids": global_rows.id.astype(int).tolist(),
            "seed": 42, "max_additivity_error_hours": max_additivity_error,
            "importance": [{"feature": label, "mean_absolute_hours": float(value)}
                           for label, value in zip(LABELS, importance)]}}
    make_plots(test, group_rows, importance, directory)
    test.to_csv(directory / "test_errors.csv", index=False)
    pd.DataFrame([{key: value for key, value in case.items() if key != "shap"} for case in cases]).to_csv(
        directory / "error_cases.csv", index=False)
    report["files"] = {name: sha256(directory / name) for name in sorted(ASSETS | {"test_errors.csv", "error_cases.csv"})}
    (directory / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def get_report(predictor, directory=DIRECTORY):
    """Кэш привязан к модели, данным, настройкам и версии кода; публикуется целиком."""
    directory = Path(directory)
    with LOCK:
        try:
            report = json.loads((directory / "report.json").read_text())
            if (report["fingerprint"] == fingerprint(predictor)
                    and all(sha256(directory / name) == digest for name, digest in report["files"].items())):
                return report
        except (OSError, ValueError, KeyError):
            pass
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="quality-", dir=directory.parent) as temp:
            temporary = Path(temp)
            report = build_report(predictor, temporary)
            for name in report["files"]:
                (temporary / name).replace(directory / name)
            (temporary / "report.json").replace(directory / "report.json")
        return report


if __name__ == "__main__":
    result = get_report(OnnxPredictor())
    print(f"Анализ готов: Test {result['overall']['count']}, {len(result['cases'])} случаев; {DIRECTORY}")
