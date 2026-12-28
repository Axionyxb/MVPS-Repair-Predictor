"""База ремонтов и подготовка признаков. Все сгенерированные записи учебные."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DB = ROOT / "repairs.db"
CATEGORIES = ["repair_type", "series"]
NUMBERS = ["mileage_km", "age_years", "days_since_repair", "car_count", "month_sin", "month_cos"]
FEATURES = CATEGORIES + NUMBERS


def build_database():
    # Фиксированный генератор; модели и метрики не используются при создании данных.
    if DB.exists():
        backup = ROOT / "backups" / "repairs_before_expansion.db"
        backup.parent.mkdir(exist_ok=True)
        if backup.exists():
            raise FileExistsError("Резервная копия уже есть; база не перезаписана.")
        with closing(sqlite3.connect(DB)) as old, closing(sqlite3.connect(backup)) as copy:
            old.backup(copy)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-12-01", "2026-11-30")
    series = np.array(["ЭД4М", "ЭП2Д", "ЭТ2М"])
    trains = pd.DataFrame({"train_id": [f"МВПС-{i+1:03d}" for i in range(160)],
        "series": rng.choice(series, 160), "initial_age": rng.uniform(1, 18, 160),
        "initial_mileage": rng.uniform(50000, 1800000, 160),
        "daily_km": rng.uniform(180, 400, 160), "car_count": rng.choice([6, 8, 10], 160)})
    types = np.array(["ТО-2", "ТО-3", "ТР-1", "ТР-2"])
    base = dict(zip(types, [8, 22, 52, 110]))
    factor = dict(zip(series, [1.05, 0.95, 1.10]))
    # Уникальные пары поезд-дата, отсортированные до расчёта исторических признаков.
    pairs = sorted(rng.choice(len(dates) * len(trains), 6000, replace=False))
    previous = {i: -30 for i in range(len(trains))}
    rows = []
    for pair in pairs:
        day, tid = divmod(int(pair), len(trains))
        tr = trains.iloc[tid]
        repair = rng.choice(types, p=[0.35, 0.30, 0.23, 0.12])
        age = float(tr.initial_age + day / 365.25)
        mileage = float(tr.initial_mileage + day * tr.daily_km)
        since = day - previous[tid]
        previous[tid] = day
        # Условная зависимость, не нормативы технического обслуживания РЖД.
        mean = base[repair] * factor[tr.series] * (1 + 0.018 * age + 0.10 * mileage / 2000000)
        mean *= (0.75 + 0.035 * tr.car_count) * (1 + 0.12 * np.tanh(since / 40))
        mean *= 1 + 0.04 * np.cos(2 * np.pi * dates[day].month / 12)
        hours = round(max(0.5, mean * rng.lognormal(-0.5 * 0.12**2, 0.12)), 2)
        rows.append([tr.train_id, tr.series, repair, str(dates[day].date()),
                     round(mileage), round(age, 2), since, int(tr.car_count), hours])
    columns = ["train_id", "series", "repair_type", "start_date", "mileage_km",
               "age_years", "days_since_repair", "car_count", "hours"]
    history = pd.DataFrame(rows, columns=columns)
    # Заявки используют признаки, известные до ремонта; часов в них нет.
    jobs = history.groupby("train_id", sort=True).tail(1).head(8).drop(columns="hours").copy()
    for i, idx in enumerate(jobs.index):
        last_date = pd.Timestamp(jobs.at[idx, "start_date"])
        arrival = pd.Timestamp("2026-12-12") + pd.Timedelta(days=i // 3)
        gap = (arrival - last_date).days
        jobs.at[idx, "days_since_repair"] = gap
        jobs.at[idx, "mileage_km"] += gap * 300
        jobs.at[idx, "age_years"] += gap / 365.25
        jobs.at[idx, "start_date"] = str(arrival.date())
    # Сначала готовим новую базу, затем атомарно заменяем старую.
    tmp = ROOT / "repairs_new.db"
    with closing(sqlite3.connect(tmp)) as conn:
        history.to_sql("repair_history", conn, index=True, index_label="id", if_exists="replace")
        jobs.reset_index(drop=True).to_sql("repair_jobs", conn, index=True, index_label="id", if_exists="replace")
        info = {"seed": 42, "rows": 6000, "generator": "data.py",
                "period": "2023-12-01 — 2026-11-30"}
        pd.DataFrame([{"description": json.dumps(info, ensure_ascii=False)}]).to_sql("dataset_info", conn, index=False)
    tmp.replace(DB)
    print(f"База создана: {len(history)} ремонтов, {len(jobs)} заявок, 160 поездов.")


def read_table(table):
    if table not in {"repair_history", "repair_jobs"}:
        raise ValueError("Неизвестная таблица")
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as conn:
        df = pd.read_sql_query(f"SELECT * FROM {table} ORDER BY start_date, id", conn)
    df["start_date"] = pd.to_datetime(df["start_date"], errors="raise")
    month = df["start_date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    if df[FEATURES].isna().any().any() or (df[NUMBERS[:4]] < 0).any().any():
        raise ValueError("Некорректные или пропущенные признаки")
    return df


def split_history(df):
    # Одну дату целиком относим только к одной выборке.
    days = sorted(df.start_date.unique())
    val_day, test_day = days[int(len(days) * 0.70)], days[int(len(days) * 0.85)]
    return (df[df.start_date < val_day].copy(),
            df[(df.start_date >= val_day) & (df.start_date < test_day)].copy(),
            df[df.start_date >= test_day].copy())


def preprocessor():
    return ColumnTransformer([("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
                              ("number", StandardScaler(), NUMBERS)])


def split_with_calibration(df, calibration_fraction=0.35):
    """Калибровка отдельно от обучения и выбора весов; Test остаётся прежним."""
    if not 0 < calibration_fraction < 1:
        raise ValueError("Доля калибровки должна находиться между 0 и 1")
    train, validation, test = split_history(df)
    days = sorted(validation.start_date.unique())
    if len(days) < 2:
        raise ValueError("Недостаточно дат для разделения Validation и Calibration")
    boundary_index = max(1, min(len(days) - 1, int(len(days) * (1 - calibration_fraction))))
    boundary = days[boundary_index]
    val = validation[validation.start_date < boundary].copy()
    calibration = validation[validation.start_date >= boundary].copy()
    return train, val, calibration, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Создание учебной базы с резервной копией")
    parser.parse_args()
    build_database()
