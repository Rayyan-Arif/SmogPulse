# Pakistan Air Quality – MLOps Pipeline

CS351 Artificial Intelligence project. Domain: **Earth & Environmental Intelligence**.

Hourly air quality and weather data for Islamabad, Karachi, Lahore, Peshawar and Quetta
(Aug 2021 – Jun 2024), used for three ML tasks:

| Task | Predicts | Trained model |
|---|---|---|
| Regression | PM2.5 right now | Random Forest |
| Classification | AQI category 1–5 (Good … Very Poor) | Random Forest |
| Time series | PM2.5 24 hours later | Decision Tree (depth 5) |

## Project structure

```
api/api.py              FastAPI app
frontend/index.html     web page (served by the API)
data/raw/               original dataset
data/processed/         cleaned dataset
features/               feature files for each task
flows/ml_pipeline.py    Prefect pipeline: clean -> validate -> features -> train -> alert
src/ingest.py           cleaning
src/validate.py         DeepChecks data validation
src/features.py         feature engineering
src/train.py            trains the best models and saves them with a timestamp
src/selecting.py        model comparison (not part of the pipeline)
src/helper.py           feature lists, data split, metrics, model loading
models/                 saved models
reports/                experiment results, final metrics, plots
tests/                  DeepChecks, metric and API tests
```

## Features used by each model

- **Regression** (target `components_pm2_5`): city, hour, day_of_week, month, 8 weather
  columns (temperature, humidity, dew point, rain, pressure, wind speed, wind direction,
  sunlight) and 6 gases (CO, NO, NO2, O3, SO2, NH3). PM10 is not used because PM2.5 is part
  of PM10.
- **Classification** (target `main_aqi`): city, hour, day_of_week, month and the 8 weather
  columns. No pollutants, because `main_aqi` is calculated from them.
- **Time series** (target `pm25_next_24h`): city, hour, month, pm25_now, pm25_lag_1h,
  pm25_lag_24h, pm25_lag_168h, pm25_avg_24h, temperature, humidity, wind speed, rain.

Split: random 80/20 for regression and classification, first 80% of the time for training
and last 20% for testing in the time series task.

## How to run (Python 3.11)

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.selecting           # compare models (optional)
python -m flows.ml_pipeline       # run the Prefect pipeline
python -m pytest -v               # tests
uvicorn api.api:app --reload      # open http://localhost:8000
```

Docker (API only):

```bash
docker build -t aqi-api .
docker run -p 8000:8000 aqi-api
```

Discord alerts: set the `DISCORD_WEBHOOK_URL` environment variable (and add it as a GitHub
secret for CI/CD).

GitHub Actions deploys `main` to Vercel after the training, pytest, and Docker checks pass.
Set `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`, and `VERCEL_TOKEN` in GitHub Actions secrets.
The deployed FastAPI app uses Python 3.12 and the runtime dependencies in `pyproject.toml`.
