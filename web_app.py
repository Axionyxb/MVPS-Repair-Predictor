"""python web_app.py — простое локальное приложение на http://127.0.0.1:8000."""
import argparse
import json
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from data import ROOT, DB, read_table
from onnx_inference import OnnxPredictor, sha256
from planning import make_schedule
from quality_analysis import ASSETS, DIRECTORY, get_report


class RepairRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)
    train_id: str = Field(min_length=1, max_length=40, pattern=r"^[\w .-]+$")
    repair_type: Literal["ТО-2", "ТО-3", "ТР-1", "ТР-2"]
    series: Literal["ЭД4М", "ЭП2Д", "ЭТ2М"]
    start_date: date
    mileage_km: float = Field(ge=0, le=100_000_000, strict=True)
    age_years: float = Field(ge=0, le=100, strict=True)
    days_since_repair: int = Field(ge=0, le=36500, strict=True)
    car_count: int = Field(ge=1, le=20, strict=True)

    def frame(self):
        frame = pd.DataFrame([self.model_dump()])
        frame["start_date"] = pd.to_datetime(frame.start_date)
        month = frame.start_date.dt.month
        frame["month_sin"] = np.sin(2 * np.pi * month / 12)
        frame["month_cos"] = np.cos(2 * np.pi * month / 12)
        return frame


def create_app(predictor_factory=OnnxPredictor):
    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.predictor = predictor_factory()
            app.state.load_error = None
        except (OSError, ValueError, KeyError) as error:
            app.state.predictor = None
            app.state.load_error = f"Модель недоступна. Выполните python export_onnx.py и перезапустите веб-приложение. {error}"
        yield

    api = FastAPI(title="Прогноз ремонта МВПС", lifespan=lifespan)
    api.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        # Не включаем ошибочное значение: NaN/Infinity сами не сериализуются в JSON.
        detail = [{"loc": item["loc"], "msg": item["msg"], "type": item["type"]}
                  for item in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    def ready(request):
        predictor = request.app.state.predictor
        if predictor is None:
            raise HTTPException(503, detail=request.app.state.load_error)
        if sha256(DB) != predictor.metadata["database_sha256"]:
            raise HTTPException(503, detail="База изменилась. Повторите обучение, экспорт и перезапустите приложение.")
        return predictor

    @api.get("/", include_in_schema=False)
    def index():
        return FileResponse(ROOT / "web/index.html")

    @api.get("/health")
    def health(request: Request):
        predictor = request.app.state.predictor
        loaded = predictor is not None
        current = loaded and sha256(DB) == predictor.metadata["database_sha256"]
        return JSONResponse({"status": "ok" if current else "unavailable", "model_loaded": bool(current),
                             "runtime": "ONNX Runtime", "detail": request.app.state.load_error if not loaded else None},
                            status_code=200 if current else 503)

    @api.get("/model-info")
    def model_info(request: Request):
        predictor = ready(request)
        card, quality = predictor.card, predictor.quality
        return {"model": card["model"], "runtime": "ONNX Runtime", "opset": card["opset"],
                "input": card["input"], "output": card["output"],
                "test_mae_hours": quality["test_MAE"], "test_rmse_hours": quality["test_RMSE"],
                "target_mae_hours": quality["target_mae_hours"],
                "coverage": predictor.uncertainty["config"]["interval_coverage"],
                "risk_threshold_hours": predictor.uncertainty["config"]["risk_error_hours"]}

    @api.get("/jobs")
    def jobs():
        records = read_table("repair_jobs")
        fields = list(RepairRequest.model_fields)
        records["start_date"] = records.start_date.dt.strftime("%Y-%m-%d")
        return {"jobs": records[fields].to_dict(orient="records")}

    @api.post("/predict")
    def predict(payload: RepairRequest, request: Request):
        predictor = ready(request)
        result = predictor.predict_with_uncertainty(payload.frame()).iloc[0].to_dict()
        return {"train_id": payload.train_id, "repair_type": payload.repair_type,
                "model": predictor.card["model"], "runtime": "ONNX Runtime", **result}

    @api.post("/schedule")
    def schedule(request: Request):
        predictor = ready(request)
        jobs = read_table("repair_jobs").reset_index(drop=True)
        bands = predictor.predict_with_uncertainty(jobs).reset_index(drop=True)
        plan = make_schedule(jobs, bands.predicted_hours.to_numpy())
        rows = []
        for i, row in plan.iterrows():
            rows.append({"train_id": row["Поезд"], "repair_type": row["Ремонт"],
                         "position": int(row["Позиция"]), "start": row["Начало"].isoformat(),
                         "end": row["Конец"].isoformat(), **bands.iloc[i].to_dict()})
        return {"positions": 2, "count": len(rows), "runtime": "ONNX Runtime", "jobs": rows}

    @api.get("/analysis")
    def analysis(request: Request):
        return get_report(ready(request))

    @api.get("/analysis/files/{name}", include_in_schema=False)
    def analysis_file(name: str, request: Request):
        if name not in ASSETS | {"test_errors.csv", "error_cases.csv"}:
            raise HTTPException(404, detail="Файл не найден")
        get_report(ready(request))
        return FileResponse(DIRECTORY / name,
                            media_type="image/png" if name.endswith(".png") else "text/csv; charset=utf-8",
                            filename=name if name.endswith(".csv") else None)

    return api


app = create_app()


def already_running(port):
    """Узнаём именно наше приложение; чужой процесс на порту не трогаем."""
    try:
        with urlopen(f"http://127.0.0.1:{port}/openapi.json", timeout=1) as response:
            schema = json.load(response)
        return (schema.get("info", {}).get("title") == "Прогноз ремонта МВПС"
                and {"/predict", "/schedule", "/model-info"}.issubset(schema.get("paths", {})))
    except (OSError, URLError, ValueError):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description="Локальное веб-приложение прогноза ремонта")
    parser.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args(argv)
    if not 1 <= arguments.port <= 65535:
        parser.error("Порт должен быть от 1 до 65535")
    if already_running(arguments.port):
        print(f"Приложение уже запущено: http://127.0.0.1:{arguments.port}")
        print("Откройте этот адрес в браузере. Повторный запуск не требуется.")
        return
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=arguments.port)


if __name__ == "__main__":
    main()
