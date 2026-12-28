"""Интервалы и эмпирический риск по отдельной калибровочной выборке.

Вероятность здесь — оценка по сопоставимым ремонтам, не индивидуальная гарантия.
90% — заданное покрытие диапазона, фактическое покрытие проверяем на Test.
При временном дрейфе/зависимых наблюдениях теорема обменности не гарантируется.
"""
import math
import numpy as np
import pandas as pd


def conformal_quantile(scores, coverage):
    """Порядковая статистика ceil((n+1)*coverage), без интерполяции квантиля."""
    scores = np.asarray(scores, dtype=float)
    if not 0 < coverage < 1 or len(scores) == 0:
        raise ValueError("Нужны оценки ошибок и покрытие между 0 и 1")
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Оценки ошибок должны быть конечными и неотрицательными")
    rank = math.ceil((len(scores) + 1) * coverage)
    return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else float("inf")


def wilson_interval(successes, count):
    """Приближённый 95% Wilson-интервал для доли, включая 0/n и n/n."""
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError("Некорректное количество наблюдений")
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return min(p, max(0.0, center - half)), max(p, min(1.0, center + half))


def fit_uncertainty(calibration, prediction, config, model_name):
    if not 0 < config["interval_coverage"] < 1:
        raise ValueError("Целевое покрытие должно находиться между 0 и 1")
    if config["risk_error_hours"] <= 0 or config["relative_tolerance"] <= 0 or config["minimum_tolerance_hours"] <= 0:
        raise ValueError("Допуски ошибки должны быть положительными")
    if config["min_group_size"] < 1:
        raise ValueError("Минимальная группа должна содержать хотя бы одну запись")
    prediction = np.asarray(prediction, dtype=float)
    if len(calibration) != len(prediction) or len(calibration) < config["min_group_size"]:
        raise ValueError("Недостаточно отдельных калибровочных записей")
    if not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("Прогнозы должны быть конечными и положительными")
    scores = abs(calibration.hours.to_numpy(dtype=float) - prediction) / prediction
    if not np.isfinite(scores).all():
        raise ValueError("Некорректная длительность в Calibration")
    if not np.isfinite(conformal_quantile(scores, config["interval_coverage"])):
        raise ValueError("Недостаточно калибровочных записей для конечного интервала такого покрытия")
    groups = {"all": sorted(scores.tolist())}
    repairs = calibration.repair_type.to_numpy()
    series = calibration.series.to_numpy()
    for repair in sorted(set(repairs)):
        groups[f"repair:{repair}"] = sorted(scores[repairs == repair].tolist())
        for train_series in sorted(set(series[repairs == repair])):
            mask = (repairs == repair) & (series == train_series)
            groups[f"repair_series:{repair}:{train_series}"] = sorted(scores[mask].tolist())
    return {"method": "split_conformal_relative_residuals_grouped",
            "model": model_name, "config": config, "groups": groups,
            "calibration_ids": calibration.id.astype(int).tolist(),
            "scope": "empirical_group_risk_not_exact_individual_probability",
            "coverage_assumption": "exchangeable calibration/future scores; not guaranteed for time drift"}


def predict_uncertainty(frame, prediction, state):
    prediction = np.asarray(prediction, dtype=float)
    if len(frame) != len(prediction) or not np.isfinite(prediction).all() or (prediction <= 0).any():
        raise ValueError("Некорректные прогнозы для оценки риска")
    config, groups = state["config"], state["groups"]
    rows = []
    for (_, job), hours in zip(frame.iterrows(), prediction):
        candidates = [f"repair_series:{job.repair_type}:{job.series}", f"repair:{job.repair_type}", "all"]
        key = next(k for k in candidates if len(groups.get(k, [])) >= config["min_group_size"])
        scores = np.asarray(groups[key], dtype=float)
        q = conformal_quantile(scores, config["interval_coverage"])
        margin = q * hours
        # У каждой заявки свой порог 6/прогноз в распределении относительных ошибок.
        misses = int(np.count_nonzero(scores > config["risk_error_hours"] / hours))
        low, high = wilson_interval(misses, len(scores))
        tolerance = max(config["minimum_tolerance_hours"], config["relative_tolerance"] * hours)
        rows.append({"predicted_hours": float(hours), "lower_hours": max(0.1, float(hours - margin)),
            "upper_hours": float(hours + margin), "nominal_coverage": config["interval_coverage"],
            "risk_threshold_hours": config["risk_error_hours"], "risk_exceed_threshold": misses / len(scores),
            "risk_ci95_low": low, "risk_ci95_high": high, "calibration_count": len(scores),
            "calibration_group": key, "tolerance_hours": float(tolerance),
            "risk_exceed_tolerance": float(np.mean(scores > tolerance / hours))})
    return pd.DataFrame(rows, index=frame.index)


def evaluate_uncertainty(test, prediction, state):
    evaluated = test.reset_index(drop=True).copy()
    bands = predict_uncertainty(evaluated, prediction, state)
    evaluated = pd.concat([evaluated, bands], axis=1)
    evaluated["signed_error"] = evaluated.predicted_hours - evaluated.hours
    evaluated["absolute_error"] = abs(evaluated.signed_error)
    evaluated["squared_error"] = evaluated.signed_error ** 2
    evaluated["interval_hit"] = evaluated.hours.between(evaluated.lower_hours, evaluated.upper_hours)
    evaluated["error_exceeds_threshold"] = evaluated.absolute_error > evaluated.risk_threshold_hours
    rows = []
    for repair, group in [("ALL", evaluated)] + list(evaluated.groupby("repair_type", sort=True)):
        error = group.absolute_error.to_numpy()
        event = group.error_exceeds_threshold.to_numpy(dtype=float)
        risk = group.risk_exceed_threshold.to_numpy()
        rows.append({"repair_type": repair, "count": len(group), "MAE": float(error.mean()),
            "RMSE": float(np.sqrt((error ** 2).mean())), "nominal_coverage": state["config"]["interval_coverage"],
            "observed_coverage": float(group.interval_hit.mean()),
            "mean_interval_width_hours": float((group.upper_hours - group.lower_hours).mean()),
            "observed_risk": float(event.mean()), "mean_predicted_risk": float(risk.mean()),
            "brier_score": float(((risk - event) ** 2).mean())})
    # Два самых ранних Test-ремонта каждого вида: выбор не зависит от ошибок.
    examples = evaluated.sort_values(["start_date", "id"]).groupby("repair_type", sort=True).head(2)
    if len(examples) != 8:
        raise ValueError("Для восьми контрольных примеров нужны хотя бы два ремонта каждого из четырёх видов")
    columns = ["id", "train_id", "repair_type", "series", "start_date", "hours", "predicted_hours",
        "signed_error", "absolute_error", "squared_error", "lower_hours", "upper_hours", "interval_hit",
        "risk_exceed_threshold", "risk_ci95_low", "risk_ci95_high", "calibration_count", "calibration_group"]
    return pd.DataFrame(rows), examples[columns].copy()
