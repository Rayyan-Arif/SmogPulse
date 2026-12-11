import pandas as pd

from src.helper import CLASSIFICATION_FEATURES, REGRESSION_FEATURES, TARGETS, TIMESERIES_FEATURES


def pm25_shifted(df: pd.DataFrame, hours: int) -> pd.Series:
    """PM2.5 of the same city `hours` hours earlier (negative = later).
    Done with a merge on the time, so missing hours in the data give NaN
    instead of the wrong value."""
    other = df[["city", "datetime", "components_pm2_5"]].copy()
    other["datetime"] = other["datetime"] + pd.Timedelta(hours=hours)
    merged = df[["city", "datetime"]].merge(other, on=["city", "datetime"], how="left")
    return merged["components_pm2_5"].values


def create_features(dataset_path: str = "data/processed/cleaned_aqi.csv") -> dict[str, str]:
    df = pd.read_csv(dataset_path, parse_dates=["datetime"])
    df = df.sort_values(["city", "datetime"]).reset_index(drop=True)

    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month

    # 1. Regression: PM2.5 right now from weather + other gases
    reg_df = df[["datetime", *REGRESSION_FEATURES, TARGETS["regression"]]]
    reg_df.to_csv("features/features_regression.csv", index=False)

    # 2. Classification: AQI class (1-5) from weather only
    #    (no pollutants, because main_aqi is calculated from them)
    clf_df = df[["datetime", *CLASSIFICATION_FEATURES, TARGETS["classification"]]]
    clf_df.to_csv("features/features_classification.csv", index=False)

    # 3. Time series: PM2.5 24 hours from now, from recent PM2.5 + weather
    ts_df = df.copy()
    ts_df["pm25_now"] = ts_df["components_pm2_5"]
    ts_df["pm25_lag_1h"] = pm25_shifted(ts_df, 1)
    ts_df["pm25_lag_24h"] = pm25_shifted(ts_df, 24)
    ts_df["pm25_lag_168h"] = pm25_shifted(ts_df, 168)
    ts_df["pm25_avg_24h"] = (
        ts_df.groupby("city").rolling("24h", on="datetime")["components_pm2_5"]
        .mean().values
    )
    ts_df["pm25_next_24h"] = pm25_shifted(ts_df, -24)

    ts_df = ts_df[["datetime", *TIMESERIES_FEATURES, TARGETS["timeseries"]]].dropna()
    ts_df.to_csv("features/features_timeseries.csv", index=False)

    print("Feature engineering done")
    return {
        "regression": "features/features_regression.csv",
        "classification": "features/features_classification.csv",
        "timeseries": "features/features_timeseries.csv",
    }


if __name__ == "__main__":
    create_features()
