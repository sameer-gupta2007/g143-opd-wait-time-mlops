
"""Serve the exported MLflow champion and emit JSON prediction logs."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import mimetypes
from pathlib import Path
import sys
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.mp007.modeling import predict_minutes
from src.mp007.schema import FEATURES


STATIC_DIR = Path(__file__).resolve().parent / "static"
mimetypes.add_type("image/webp", ".webp")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    patients_ahead: int = Field(ge=0)
    doctors_on_duty: int = Field(ge=0)
    arrival_hour: int = Field(ge=0, le=23)
    avg_consult_min: float = Field(ge=2)
    lab_tests_pending: int = Field(ge=0, le=70)
    distance_km: float = Field(ge=0)
    department: str
    wing: str


class PredictionResponse(BaseModel):
    prediction: float


class PredictionJsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            "prediction": record.prediction,
            "latency_ms": record.latency_ms,
        }, allow_nan=False)


prediction_logger = logging.getLogger("mp007.predictions")
prediction_logger.setLevel(logging.INFO)
prediction_logger.propagate = False
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(PredictionJsonFormatter())
prediction_logger.addHandler(handler)


def create_app(model_path=None):
    if model_path is None:
        model_path = Path(__file__).resolve().parents[1] / "models" / "model.joblib"

    @asynccontextmanager
    async def lifespan(application):
        application.state.model = joblib.load(model_path)
        yield

    application = FastAPI(title="MP007 OPD Waiting Time", lifespan=lifespan)

    application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @application.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        started = perf_counter()
        features = pd.DataFrame([payload.model_dump()], columns=FEATURES)
        prediction = float(predict_minutes(request.app.state.model, features)[0])
        prediction_logger.info("prediction", extra={
            "prediction": prediction,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
        })
        return PredictionResponse(prediction=prediction)

    return application


app = create_app()
