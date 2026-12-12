import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.helper import (
    AQI_LABELS,
    CLASSIFICATION_FEATURES,
    REGRESSION_FEATURES,
    TIMESERIES_FEATURES,
    load_latest_model,
)

City = Literal["Islamabad", "Karachi", "Lahore", "Peshawar", "Quetta"]


class WeatherFeatures(BaseModel):
    city: City
    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    temperature_2m: float
    relative_humidity_2m: float = Field(ge=0, le=100)
    dew_point_2m: float
    precipitation: float = Field(ge=0)
    surface_pressure: float
    wind_speed_10m: float = Field(ge=0)
    wind_direction_10m: float = Field(ge=0, le=360)
    shortwave_radiation: float = Field(ge=0)


class RegressionFeatures(WeatherFeatures):
    components_co: float = Field(ge=0)
    components_no: float = Field(ge=0)
    components_no2: float = Field(ge=0)
    components_o3: float = Field(ge=0)
    components_so2: float = Field(ge=0)
    components_nh3: float = Field(ge=0)


class TimeSeriesFeatures(BaseModel):
    city: City
    hour: int = Field(ge=0, le=23)
    month: int = Field(ge=1, le=12)
    pm25_now: float = Field(ge=0)
    pm25_lag_1h: float = Field(ge=0)
    pm25_lag_24h: float = Field(ge=0)
    pm25_lag_168h: float = Field(ge=0)
    pm25_avg_24h: float = Field(ge=0)
    temperature_2m: float
    relative_humidity_2m: float = Field(ge=0, le=100)
    wind_speed_10m: float = Field(ge=0)
    precipitation: float = Field(ge=0)


def pm25_category(pm25: float) -> str:
    """Same PM2.5 bands as the dataset's AQI (1 = Good ... 5 = Very Poor)."""
    for limit, label in [(10, "Good"), (25, "Fair"), (50, "Moderate"), (75, "Poor")]:
        if pm25 < limit:
            return label
    return "Very Poor"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.reg_model = load_latest_model("regression_model")
    app.state.cls_model = load_latest_model("classification_model")
    app.state.ts_model = load_latest_model("timeseries_model")
    yield


app = FastAPI(title="Pakistan AQI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict/regression")
def predict_regression(payload: RegressionFeatures):
    row = pd.DataFrame([payload.model_dump()])[REGRESSION_FEATURES]
    pm25 = max(float(app.state.reg_model.predict(row)[0]), 0)
    return {"predicted_pm2_5": round(pm25, 2), "category": pm25_category(pm25)}


@app.post("/predict/classification")
def predict_classification(payload: WeatherFeatures):
    row = pd.DataFrame([payload.model_dump()])[CLASSIFICATION_FEATURES]
    aqi = int(app.state.cls_model.predict(row)[0])
    return {"predicted_aqi": aqi, "category": AQI_LABELS[aqi]}


@app.post("/predict/timeseries")
def predict_timeseries(payload: TimeSeriesFeatures):
    row = pd.DataFrame([payload.model_dump()])[TIMESERIES_FEATURES]
    pm25 = max(float(app.state.ts_model.predict(row)[0]), 0)
    return {"predicted_pm2_5_next_24h": round(pm25, 2), "category": pm25_category(pm25)}


@app.post("/predict/upload/{model_type}")
async def predict_from_file(
    model_type: Literal["regression", "classification", "timeseries"],
    file: UploadFile = File(...),
):
    filename = (file.filename or "").lower()
    raw_bytes = await file.read()

    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
    elif filename.endswith(".json"):
        parsed = json.loads(raw_bytes.decode("utf-8"))
        df = pd.DataFrame(parsed if isinstance(parsed, list) else [parsed])
    else:
        raise HTTPException(status_code=400, detail="Upload a .csv or .json file.")

    required = {
        "regression": REGRESSION_FEATURES,
        "classification": CLASSIFICATION_FEATURES,
        "timeseries": TIMESERIES_FEATURES,
    }[model_type]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required columns: {missing}")

    features = df[required]
    if model_type == "classification":
        preds = [{"predicted_aqi": int(p), "category": AQI_LABELS[int(p)]}
                 for p in app.state.cls_model.predict(features)]
    elif model_type == "regression":
        preds = [{"predicted_pm2_5": round(max(float(p), 0), 2)}
                 for p in app.state.reg_model.predict(features)]
    else:
        preds = [{"predicted_pm2_5_next_24h": round(max(float(p), 0), 2)}
                 for p in app.state.ts_model.predict(features)]

    return {"model": model_type, "count": len(preds), "predictions": preds}


frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
