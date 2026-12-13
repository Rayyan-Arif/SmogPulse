"""Model comparison (NOT part of the Prefect pipeline).

Tries several models for each task and saves the results + plots in reports/.
The best model of each task is then used in src/train.py.

Run:  python -m src.selecting
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.helper import get_metrics, make_model, split_data

reports_dir = Path("reports")
plots_dir = reports_dir / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)
max_svm_train_rows = 10000

candidates = {
    "regression": {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "decision_tree_no_limit": DecisionTreeRegressor(random_state=42),
        "decision_tree_depth_15": DecisionTreeRegressor(max_depth=15, min_samples_leaf=10,
                                                        random_state=42),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    },
    "classification": {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "svm": SVC(class_weight="balanced", random_state=42),
        "decision_tree_no_limit": DecisionTreeClassifier(random_state=42),
        "decision_tree_depth_10": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50,
                                                         class_weight="balanced",
                                                         random_state=42),
        "decision_tree_depth_15": DecisionTreeClassifier(max_depth=15, min_samples_leaf=10,
                                                         random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=42, class_weight="balanced", n_jobs=-1),
    },
    "timeseries": {
        "decision_tree_no_limit": DecisionTreeRegressor(random_state=42),
        "decision_tree_depth_5": DecisionTreeRegressor(max_depth=5, random_state=42),
        "decision_tree_depth_10": DecisionTreeRegressor(max_depth=10, min_samples_leaf=200,
                                                        random_state=42),
        "random_forest": RandomForestRegressor( n_estimators=100, random_state=42, n_jobs=-1),
    },
}

records = []
for task, models in candidates.items():
    df = pd.read_csv(f"features/features_{task}.csv", parse_dates=["datetime"])
    X_train, X_test, y_train, y_test = split_data(df, task)
    print(f"\n=== {task} ({len(X_train)} train / {len(X_test)} test rows) ===")

    # baseline every model must beat
    if task == "classification":
        baseline = [y_train.mode()[0]] * len(y_test)  # always the most common class
    elif task == "regression":
        baseline = [y_train.mean()] * len(y_test)  # always the average PM2.5
    else:
        baseline = X_test["pm25_now"]  # "tomorrow will be the same as now"
    test_m = get_metrics(task, y_test, baseline)
    print(f"{'baseline':26s} -> test {test_m}")
    records.append({"task": task, "model_name": "baseline", "split": "test", **test_m})

    for name, estimator in models.items():
        model = make_model(estimator, list(X_train.columns))
        if name == "svm":  # SVM is too slow on 100k rows, train it on a sample
            model.fit(X_train.sample(max_svm_train_rows, random_state=42),
                      y_train.sample(max_svm_train_rows, random_state=42))
        else:
            model.fit(X_train, y_train)

        train_m = get_metrics(task, y_train, model.predict(X_train))
        test_m = get_metrics(task, y_test, model.predict(X_test))
        print(f"{name:26s} -> train {train_m} | test {test_m}")
        records.append({"task": task, "model_name": name, "split": "train", **train_m})
        records.append({"task": task, "model_name": name, "split": "test", **test_m})

results = pd.DataFrame(records)
results.to_csv(reports_dir / "experiment_results.csv", index=False)
print("\nSaved reports/experiment_results.csv")

# one bar chart per task: train vs test score of every model
for task, metric in [("regression", "r2"), ("classification", "f1_score"), ("timeseries", "r2")]:
    table = (results[results["task"] == task]
             .pivot(index="model_name", columns="split", values=metric))
    ax = table[[c for c in ["train", "test"] if c in table]].plot.bar(figsize=(9, 5), rot=20)
    ax.set_title(f"{task.title()} models - {metric} (train vs test)")
    ax.set_ylabel(metric)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{task}_model_comparison.png")
    plt.close()
print("Saved plots to reports/plots/")
