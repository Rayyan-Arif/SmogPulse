from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CITIES = ["Islamabad", "Karachi", "Lahore", "Peshawar", "Quetta"]

WEATHER = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
    "surface_pressure", "wind_speed_10m", "wind_direction_10m", "shortwave_radiation",
]

# Features used by each model (the API and the tests use these same lists)
REGRESSION_FEATURES = ["city", "hour", "day_of_week", "month", *WEATHER,
                       "components_co", "components_no", "components_no2",
                       "components_o3", "components_so2", "components_nh3"]

CLASSIFICATION_FEATURES = ["city", "hour", "day_of_week", "month", *WEATHER]

TIMESERIES_FEATURES = ["city", "hour", "month", "pm25_now", "pm25_lag_1h", "pm25_lag_24h",
                       "pm25_lag_168h", "pm25_avg_24h", "temperature_2m",
                       "relative_humidity_2m", "wind_speed_10m", "precipitation"]

TARGETS = {
    "regression": "components_pm2_5",
    "classification": "main_aqi",
    "timeseries": "pm25_next_24h",
}

AQI_LABELS = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very Poor"}


def make_model(estimator, features: list[str]) -> Pipeline:
    """One-hot encode the city, scale the numbers, then the model."""
    numeric = [f for f in features if f != "city"]
    prep = ColumnTransformer([
        ("city", OneHotEncoder(categories=[CITIES], handle_unknown="ignore"), ["city"]),
        ("num", StandardScaler(), numeric),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def split_data(df, task: str):
    """Regression / classification: random 80/20 split.
    Time series: first 80% of the time for training, last 20% for testing."""
    features = {"regression": REGRESSION_FEATURES, "classification": CLASSIFICATION_FEATURES,
                "timeseries": TIMESERIES_FEATURES}[task]
    X, y = df[features], df[TARGETS[task]]

    if task == "timeseries":
        cut = df["datetime"].quantile(0.8)
        train, test = df["datetime"] < cut, df["datetime"] >= cut
        return X[train], X[test], y[train], y[test]

    stratify = y if task == "classification" else None
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)


def get_metrics(task: str, y_true, y_pred) -> dict:
    if task == "classification":
        return {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "f1_score": round(f1_score(y_true, y_pred, average="macro"), 4),
        }
    return {
        "mae": round(mean_absolute_error(y_true, y_pred), 2),
        "rmse": round(mean_squared_error(y_true, y_pred) ** 0.5, 2),
        "r2": round(r2_score(y_true, y_pred), 4),
    }


def load_latest_model(model_prefix: str):
    models_dir = Path(__file__).resolve().parents[1] / "models"
    files = list(models_dir.glob(f"{model_prefix}_*.joblib"))

    if not files:
        raise FileNotFoundError(f"No models found for '{model_prefix}' in '{models_dir}'")

    # file names end with the training time (YYYY-MM-DD_HH-MM-SS), so the
    # biggest name is the newest model
    latest_file = max(files, key=lambda p: p.name)
    return joblib.load(latest_file)
