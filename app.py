"""python app.py; --train повторяет обучение; --no-show сохраняет графики без окон."""
import argparse
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import torch
from data import ROOT, DB, FEATURES, read_table, split_with_calibration
from model import RepairNet, predict_hours
from train import RESULTS, run_experiments, metrics
from uncertainty import predict_uncertainty, evaluate_uncertainty
from planning import make_schedule


def explain_metrics():
    print("\n=== MAE И RMSE НА ЯЗЫКЕ МАТЕМАТИКИ ===")
    print("y_i — фактические часы; yhat_i — прогноз; n — число проверяемых ремонтов.")
    print("MAE = (1/n) * sum(|y_i - yhat_i|). Средняя абсолютная ошибка, часы.")
    print("RMSE = sqrt((1/n) * sum((y_i - yhat_i)^2)). Корень из среднего квадратов ошибок, часы.")
    actual, forecast = np.array([50, 30, 40]), np.array([52, 34, 46])
    error = forecast - actual
    print(pd.DataFrame({"Факт": actual, "Прогноз": forecast, "Ошибка": error,
                        "Модуль": abs(error), "Квадрат": error ** 2}).to_string(index=False))
    print("MAE = (2 + 4 + 6) / 3 = 4 ч.")
    print("RMSE = sqrt((4 + 16 + 36) / 3) = 4.32 ч.")
    print("Это поясняющий пример. Для одной заявки абсолютная ошибка равна |факт - прогноз|.")
    print("У новых заявок факта пока нет: их фактическую ошибку сейчас вычислить нельзя.")


def load_predictor(meta, uncertainty):
    name = meta["selected_neural"]
    checkpoint_path = RESULTS / f"{name}.pt"
    if uncertainty["model"] != name:
        raise ValueError("Калибровка относится к другой модели; повторите --train")
    for path, key in [(checkpoint_path, "checkpoint_sha256"),
                      (RESULTS / "preprocessor.joblib", "preprocessor_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != uncertainty[key]:
            raise ValueError("Модель или подготовка признаков изменились после калибровки; повторите --train")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    net = RepairNet(checkpoint["input_size"], checkpoint["layers"], checkpoint["dropout"])
    net.load_state_dict(checkpoint["state_dict"])
    prep = joblib.load(RESULTS / "preprocessor.joblib")

    def predict_each(frame):
        # Отдельный вызов для каждой заявки: восемь последовательных вызовов модели.
        output = []
        for i in range(len(frame)):
            x = prep.transform(frame.iloc[[i]][FEATURES]).astype("float32")
            output.append(float(predict_hours(net, x, checkpoint["target_mean"], checkpoint["target_scale"])[0]))
        return np.asarray(output)
    return predict_each


def show_quality(meta):
    quality = json.loads((RESULTS / "quality_summary.json").read_text())
    status = "ДОСТИГНУТА" if quality["target_met"] else "НЕ ДОСТИГНУТА"
    print(f"\n=== ПРЕДВАРИТЕЛЬНАЯ ЦЕЛЬ: MAE <= {quality['target_mae_hours']:g} ЧАСОВ ===")
    print("Рабочий критерий автора до согласования с заказчиком: средний промах не больше четверти суток.")
    print("Критерий введён после прежних экспериментов: это повторная оценка исторического Test.")
    print(f"Выбранная по Validation сеть: {meta['selected_neural']}.")
    print(f"Test MAE = {quality['test_MAE']:.2f} ч; RMSE = {quality['test_RMSE']:.2f} ч. Цель {status}.")
    print(f"Калибровочные интервалы: задано {quality['nominal_coverage']:.0%}, "
          f"на Test фактически покрыто {quality['observed_test_coverage']:.1%} ремонтов.")
    print(f"Ошибка > 6 ч на Test: факт {quality['observed_test_risk']:.1%}, "
          f"средняя оценка риска {quality['mean_predicted_risk']:.1%}.")
    print("\n=== ТРИ ЭКСПЕРИМЕНТА: ОШИБКИ В ЧАСАХ ===")
    print(pd.read_csv(RESULTS / "metrics.csv").round(2).to_string(index=False))
    print("\nMAE = среднее |факт - прогноз|; RMSE = корень из среднего квадратов ошибок.")


def check_eight(config, predict, state):
    _, _, _, test = split_with_calibration(read_table("repair_history"),
        config["quality"]["calibration_fraction_of_validation"])
    examples = test.sort_values(["start_date", "id"]).groupby("repair_type", sort=True).head(2)
    if len(examples) != 8:
        raise ValueError("Ожидается восемь контрольных записей: по две каждого вида ремонта")
    _, checked = evaluate_uncertainty(examples, predict(examples), state)
    checked.to_csv(RESULTS / "check_8.csv", index=False)
    columns = ["train_id", "repair_type", "hours", "predicted_hours", "absolute_error", "squared_error",
               "risk_exceed_threshold", "interval_hit"]
    print("\n=== 8 КОНТРОЛЬНЫХ ИНФЕРЕНСОВ: ФАКТ ИЗВЕСТЕН ===")
    print("По два самых ранних Test-ремонта каждого вида; примеры выбраны без просмотра ошибок.")
    display = checked[columns].copy()
    display["risk_exceed_threshold"] *= 100
    display = display.rename(columns={"hours": "Факт,ч", "predicted_hours": "Прогноз,ч",
        "absolute_error": "|Ошибка|,ч", "squared_error": "Ошибка²,ч²",
        "risk_exceed_threshold": "Оценка риска >6ч,%", "interval_hit": "Факт в интервале"})
    print(display.round(2).to_string(index=False))
    scores = metrics(checked.hours, checked.predicted_hours)
    print(f"Только по этим 8: MAE {scores['MAE']:.2f} ч; RMSE {scores['RMSE']:.2f} ч. "
          "Общая оценка выше рассчитана по всем 885 Test-ремонтам.")
    return checked


def plot_results(jobs, bands, schedule, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True,
                              gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
    y = np.arange(len(jobs))
    axes[0].errorbar(bands.predicted_hours, y,
        xerr=np.vstack([bands.predicted_hours - bands.lower_hours, bands.upper_hours - bands.predicted_hours]),
        fmt="o", capsize=5, color="#2878b5")
    axes[0].set_yticks(y, [f"{r.train_id} / {r.repair_type}" for _, r in jobs.iterrows()])
    axes[0].invert_yaxis()
    coverage = bands.nominal_coverage.iloc[0]
    axes[0].set(title=f"Прогноз и интервал целевого покрытия {coverage:.0%}", xlabel="Длительность, часы")
    axes[1].barh(y, bands.risk_exceed_threshold * 100, color="#bc7422", alpha=0.8)
    axes[1].errorbar(bands.risk_exceed_threshold * 100, y,
        xerr=np.vstack([(bands.risk_exceed_threshold - bands.risk_ci95_low) * 100,
                        (bands.risk_ci95_high - bands.risk_exceed_threshold) * 100]),
        fmt="none", ecolor="#333333", capsize=3)
    threshold = bands.risk_threshold_hours.iloc[0]
    axes[1].set(xlim=(0, 100), title=f"Оценка риска ошибки > {threshold:g} ч",
                xlabel="Риск, %; усики — 95% Wilson-интервал")
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("8 новых заявок: фактическая длительность ещё неизвестна")
    fig.savefig(RESULTS / "prediction_intervals.png", dpi=150)

    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    palette = {"ТО-2": "#2878b5", "ТО-3": "#188d7c", "ТР-1": "#b36b16", "ТР-2": "#8054ae"}
    for _, row in schedule.iterrows():
        start, end = mdates.date2num(row["Начало"]), mdates.date2num(row["Конец"])
        ax.barh(row["Позиция"], end - start, left=start, height=0.5,
                color=palette.get(row["Ремонт"], "#777777"), edgecolor="white")
        ax.annotate(f"{row['Поезд']} · {row['Ремонт']}", ((start + end) / 2, row["Позиция"]),
                    xytext=(0, 24), textcoords="offset points", ha="center", fontsize=7, rotation=20)
    ax.set_yticks([1, 2], ["Позиция 1", "Позиция 2"])
    ax.set_ylim(0.4, 2.8)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m\n%H:%M"))
    ax.set(title="Предварительное расписание по точечным прогнозам", xlabel="Дата и время")
    ax.grid(axis="x", alpha=0.2)
    fig.savefig(RESULTS / "schedule.png", dpi=150)
    if show:
        import matplotlib.image as mpimg
        for filename, title in [("learning_curves.png", "Обучение PyTorch"), ("model_comparison.png", "Сравнение моделей")]:
            viewer, axis = plt.subplots(figsize=(11, 6), layout="constrained")
            axis.imshow(mpimg.imread(RESULTS / filename))
            axis.axis("off")
            viewer.canvas.manager.set_window_title(title)
        print("\nОткрыты графики. Закройте окна для завершения программы.")
        plt.show()
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description="МВПС: цель, восемь прогнозов и оценка неопределённости")
    parser.add_argument("--train", action="store_true", help="Повторить три эксперимента и калибровку")
    parser.add_argument("--no-show", action="store_true", help="Сохранить графики без открытия окон")
    parser.add_argument("--check-eight", action="store_true", help="Восемь Test-инференсов с известным фактом")
    parser.add_argument("--explain-metrics", action="store_true", help="Формулы MAE/RMSE с числовым примером")
    args = parser.parse_args()
    if args.explain_metrics:
        explain_metrics()
        return
    config = json.loads((ROOT / "configs/train.json").read_text())
    meta_path = RESULTS / "experiment.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.train or meta.get("protocol_version") != 2 or not (RESULTS / "uncertainty.json").exists():
        meta = run_experiments()
    if hashlib.sha256(DB.read_bytes()).hexdigest() != meta["database_sha256"] or meta["config"] != config:
        raise ValueError("База или настройки изменились. Выполните python app.py --train")
    state = json.loads((RESULTS / "uncertainty.json").read_text())
    predict = load_predictor(meta, state)
    show_quality(meta)
    if args.check_eight:
        check_eight(config, predict, state)
        return
    jobs = read_table("repair_jobs").reset_index(drop=True)
    if len(jobs) != 8:
        raise ValueError("Для текущей демонстрации ожидаются ровно 8 новых заявок")
    hours = predict(jobs)
    bands = predict_uncertainty(jobs, hours, state)
    result = pd.concat([jobs[["id", "train_id", "series", "repair_type", "start_date"]], bands], axis=1)
    result["actual_hours"], result["absolute_error"] = np.nan, np.nan
    result.to_csv(RESULTS / "inference_8.csv", index=False)
    result.to_json(RESULTS / "inference_8.json", orient="records", force_ascii=False, indent=2, date_format="iso")
    print("\n=== 8 ОТДЕЛЬНЫХ ИНФЕРЕНСОВ: НОВЫЕ ЗАЯВКИ ===")
    for i, row in result.iterrows():
        print(f"{i + 1}. {row.train_id} / {row.repair_type}: прогноз {row.predicted_hours:.1f} ч; "
              f"интервал [{row.lower_hours:.1f}; {row.upper_hours:.1f}] ч; "
              f"риск ошибки > {row.risk_threshold_hours:g} ч: {row.risk_exceed_threshold:.1%} "
              f"(95% ДИ {row.risk_ci95_low:.1%}–{row.risk_ci95_high:.1%}; n={row.calibration_count}).")
    schedule = make_schedule(jobs, hours)
    schedule.to_csv(RESULTS / "schedule.csv", index=False)
    print("\n=== ПРЕДВАРИТЕЛЬНОЕ РАСПИСАНИЕ ===")
    display = schedule.copy()
    for column in ["Начало", "Конец"]:
        display[column] = display[column].dt.strftime("%d.%m.%Y %H:%M")
    print(display.round({"Часы": 1}).to_string(index=False))
    plot_results(jobs, bands, schedule, not args.no_show)


if __name__ == "__main__":
    main()
