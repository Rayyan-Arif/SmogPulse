from pathlib import Path

import pandas as pd
import pytest
from deepchecks.tabular import Dataset
from deepchecks.tabular.checks import FeatureDrift
from deepchecks.tabular.suites import data_integrity, train_test_validation
from fastapi.testclient import TestClient

from api.api import app
from src.helper import TARGETS, TIMESERIES_FEATURES, load_latest_model, split_data

cleaned_data_path = Path("data/processed/cleaned_aqi.csv")
timeseries_features_path = Path("features/features_timeseries.csv")
metrics_path = Path("reports/final_model_metrics.csv")

# the best models must stay at least this good (a bit below today's results)
MIN_SCORES = {"regression": ("r2", 0.85), "classification": ("f1_score", 0.45),
              "timeseries": ("r2", 0.60)}


def test_data_integrity():
    if not cleaned_data_path.exists():
        pytest.fail(f"Cleaned dataset not found at {cleaned_data_path}")

    df = pd.read_csv(cleaned_data_path).drop(columns=["datetime"]).sample(10000, random_state=42)
    dataset = Dataset(df, label="main_aqi", cat_features=["city"])

    suite = data_integrity()
    # Feature-Feature Correlation is removed: the gases really are correlated
    # (they come from the same traffic/burning), so this check is not an error.
    for index, check in list(suite.checks.items()):
        if type(check).__name__ == "FeatureFeatureCorrelation":
            suite.remove(index)

    result = suite.run(dataset)
    assert result.passed(), f"Data integrity checks failed:\n{result.get_not_passed_checks()}"


def test_timeseries_train_test_drift_and_validation():
    if not timeseries_features_path.exists():
        pytest.fail(f"Time-series features not found at {timeseries_features_path}")

    df = pd.read_csv(timeseries_features_path, parse_dates=["datetime"])
    X_train, X_test, y_train, y_test = split_data(df, "timeseries")
    target = TARGETS["timeseries"]
    train_ds = Dataset(X_train.assign(**{target: y_train}).sample(10000, random_state=42),
                       label=target, features=TIMESERIES_FEATURES, cat_features=["city"])
    test_ds = Dataset(X_test.assign(**{target: y_test}).sample(10000, random_state=42),
                      label=target, features=TIMESERIES_FEATURES, cat_features=["city"])

    suite = train_test_validation()
    # The test part is the last 20% of the time (Dec 2023 - Jun 2024), so the
    # months are different from training on purpose. The default drift checks
    # always flag that, so we replace them with a drift check on every feature
    # except the calendar ones (month, hour).
    for index, check in list(suite.checks.items()):
        if type(check).__name__ in ("FeatureDrift", "MultivariateDrift"):
            suite.remove(index)
    no_calendar = [f for f in TIMESERIES_FEATURES if f not in ("month", "hour")]
    suite.add(FeatureDrift(columns=no_calendar).add_condition_drift_score_less_than())

    result = suite.run(train_dataset=train_ds, test_dataset=test_ds,
                       model=load_latest_model("timeseries_model"))
    print(result.get_not_passed_checks())
    assert result.passed(), f"Train-test validation failed:\n{result.get_not_passed_checks()}"


def test_saved_model_performance_metrics():
    if not metrics_path.exists():
        pytest.fail(f"Metrics report not found at {metrics_path}")

    metrics = pd.read_csv(metrics_path).set_index("task")
    for task, (metric, minimum) in MIN_SCORES.items():
        score = metrics.loc[task, metric]
        assert score >= minimum, f"{task} {metric} = {score} is below {minimum}"


def test_fastapi():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        payload = {"city": "Lahore", "hour": 9, "month": 1, "pm25_now": 180,
                   "pm25_lag_1h": 170, "pm25_lag_24h": 210, "pm25_lag_168h": 150,
                   "pm25_avg_24h": 190, "temperature_2m": 12.5, "relative_humidity_2m": 85,
                   "wind_speed_10m": 3.2, "precipitation": 0}
        response = client.post("/predict/timeseries", json=payload)
        assert response.status_code == 200
        assert response.json()["predicted_pm2_5_next_24h"] >= 0

        # wrong city / humidity above 100 must be rejected
        bad = {**payload, "city": "Paris", "relative_humidity_2m": 140}
        assert client.post("/predict/timeseries", json=bad).status_code == 422

        weather = {"city": "Karachi", "hour": 14, "day_of_week": 3, "month": 6,
                   "temperature_2m": 33, "relative_humidity_2m": 60, "dew_point_2m": 24,
                   "precipitation": 0, "surface_pressure": 1002, "wind_speed_10m": 18,
                   "wind_direction_10m": 230, "shortwave_radiation": 800}
        response = client.post("/predict/classification", json=weather)
        assert response.status_code == 200
        assert 1 <= response.json()["predicted_aqi"] <= 5

        gases = {"components_co": 400, "components_no": 1, "components_no2": 10,
                 "components_o3": 80, "components_so2": 8, "components_nh3": 5}
        response = client.post("/predict/regression", json={**weather, **gases})
        assert response.status_code == 200

        # file upload: first 5 rows of the regression feature file
        csv = pd.read_csv("features/features_regression.csv", nrows=5).to_csv(index=False)
        response = client.post("/predict/upload/regression",
                               files={"file": ("rows.csv", csv, "text/csv")})
        assert response.status_code == 200
        assert response.json()["count"] == 5
