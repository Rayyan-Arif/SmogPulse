"""Trains the BEST model of each task (chosen in src/selecting.py) and saves it.

Every run saves new model files with a timestamp in the name, so older
versions are kept in models/ and the API always loads the newest one.
"""

from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.helper import get_metrics, make_model, split_data

# Best models from reports/experiment_results.csv
BEST_MODELS = {
    # Decision Tree depth 15: test R2 0.9667 (Decision Tree depth 15: 0.936, linear models: 0.918)
    "random_forest": RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=-1),
    # Decision Tree depth 15: test F1 0.698 (Decision Tree depth 15: 0.55, logistic regression 0.34, SVM 0.41)
    "random_forest": RandomForestClassifier(n_estimators=100,random_state=42,class_weight="balanced",n_jobs=-1),
    # Decision Tree depth 5: test R2 0.69 (baseline "same as now": 0.65)
    "timeseries": DecisionTreeRegressor(max_depth=5, random_state=42),
}


def train_models(
    features_paths={
        "regression": "features/features_regression.csv",
        "classification": "features/features_classification.csv",
        "timeseries": "features/features_timeseries.csv",
    }
):
    models_dir = Path("models")
    reports_dir = Path("reports")
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    run_timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    records = []

    for task, estimator in BEST_MODELS.items():
        df = pd.read_csv(features_paths[task], parse_dates=["datetime"])
        X_train, X_test, y_train, y_test = split_data(df, task)

        model = make_model(estimator, list(X_train.columns))
        model.fit(X_train, y_train)

        train_metrics = get_metrics(task, y_train, model.predict(X_train))
        test_metrics = get_metrics(task, y_test, model.predict(X_test))
        print(f"=== {task} ({type(estimator).__name__}) ===")
        print("Train:", train_metrics)
        print("Test :", test_metrics)

        joblib.dump(model, models_dir / f"{task}_model_{run_timestamp}.joblib")
        records.append({"task": task, "model_name": type(estimator).__name__,
                        "params": str(estimator.get_params()),
                        "version": run_timestamp, **test_metrics})

    pd.DataFrame(records).to_csv(reports_dir / "final_model_metrics.csv", index=False)
    print("\nSaved models to models/ and metrics to reports/final_model_metrics.csv")
    return True, run_timestamp


if __name__ == "__main__":
    train_models()
