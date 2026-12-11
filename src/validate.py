import pandas as pd
from deepchecks.tabular import Dataset, Suite
from deepchecks.tabular.checks import DataDuplicates, MixedDataTypes, PercentOfNulls


def validate_data(dataset_path: str = "data/processed/cleaned_aqi.csv") -> str:
    df = pd.read_csv(dataset_path)
    ds = Dataset(df, label="main_aqi", cat_features=["city"])

    suite = Suite(
        "AQI Data Validation",
        PercentOfNulls().add_condition_percent_of_nulls_not_greater_than(0),
        DataDuplicates().add_condition_ratio_less_or_equal(0),
        MixedDataTypes().add_condition_rare_type_ratio_not_in_range((0.01, 0.1)),
    )
    result = suite.run(ds)

    # simple rule checks on top of deepchecks
    rules_ok = (
        df["main_aqi"].between(1, 5).all()
        and df["relative_humidity_2m"].between(0, 100).all()
        and (df["components_pm2_5"] >= 0).all()
        and df["city"].nunique() == 5
    )

    if result.passed() and rules_ok:
        print("Dataset passed all checks!")
        return dataset_path

    print(result.get_not_passed_checks())
    raise ValueError("Dataset failed validation!")


if __name__ == "__main__":
    validate_data()
