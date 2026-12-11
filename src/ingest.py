import pandas as pd

POLLUTANTS = [
    "components_co", "components_no", "components_no2", "components_o3",
    "components_so2", "components_pm2_5", "components_pm10", "components_nh3",
]


def clean_aqi_data(
    raw_path: str = "data/raw/aqi_with_city.csv",
    out_path: str = "data/processed/cleaned_aqi.csv",
) -> str:
    df = pd.read_csv(raw_path)

    df["datetime"] = pd.to_datetime(df["datetime"])
    df["city"] = df["city"].str.strip().str.title()

    # remove empty and repeated rows
    df = df.dropna()
    df = df.drop_duplicates(subset=["city", "datetime"])

    # keep values inside physical limits
    df["relative_humidity_2m"] = df["relative_humidity_2m"].clip(0, 100)
    df["precipitation"] = df["precipitation"].clip(lower=0)
    df[POLLUTANTS] = df[POLLUTANTS].clip(lower=0)

    # cap extreme pollution spikes (top 0.1%) so they don't dominate training
    for col in POLLUTANTS:
        df[col] = df[col].clip(upper=df[col].quantile(0.999))

    df = df.sort_values(["city", "datetime"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df)} rows to {out_path}")
    return out_path


if __name__ == "__main__":
    clean_aqi_data()
