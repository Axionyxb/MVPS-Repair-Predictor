"""Предварительное расписание по готовым прогнозам длительности."""
import numpy as np
import pandas as pd


def make_schedule(jobs, hours, positions=2):
    if positions < 1:
        raise ValueError("Нужна хотя бы одна ремонтная позиция")
    if len(jobs) == 0 or len(jobs) != len(hours) or jobs.start_date.isna().any():
        raise ValueError("Заявки и прогнозы должны быть непустыми, одной длины и с корректными датами")
    free, train_free, rows = [jobs.start_date.min()] * positions, {}, []
    for (_, job), duration in zip(jobs.iterrows(), hours):
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Длительность должна быть конечной и положительной")
        position = int(np.argmin(free))
        start = max(job.start_date, free[position], train_free.get(job.train_id, job.start_date))
        end = start + pd.Timedelta(hours=float(duration))
        rows.append([job.train_id, job.repair_type, position + 1, start, end, duration])
        free[position], train_free[job.train_id] = end, end
    return pd.DataFrame(rows, columns=["Поезд", "Ремонт", "Позиция", "Начало", "Конец", "Часы"])
