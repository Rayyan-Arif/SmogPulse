import json
import os
import urllib.request
from pathlib import Path

from prefect import flow, task

from src.features import create_features
from src.ingest import clean_aqi_data
from src.train import train_models
from src.validate import validate_data


import utils.transport
import utils.session
@task(name="clean_aqi_data", retries=2, retry_delay_seconds=5)
def clean_aqi_data_task(raw_path: str = "data/raw/aqi_with_city.csv") -> str:
    if not Path(raw_path).exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    return clean_aqi_data(raw_path=raw_path)


@task(name="validate_with_deepchecks", retries=1, retry_delay_seconds=5)
def validate_task(dataset_path: str) -> str:
    return validate_data(dataset_path)


@task(name="build_features", retries=1, retry_delay_seconds=5)
def build_features_task(validated_csv: str) -> dict[str, str]:
    return create_features(validated_csv)


@task(name="train_models", retries=1, retry_delay_seconds=5)
def train_models_task(features_paths: dict[str, str]):
    return train_models(features_paths)


def send_alert(title: str, message: str) -> None:
    """Send a message to Discord. Set DISCORD_WEBHOOK_URL to turn it on."""
    webhook_url = os.getenv("DISCORD_WEBHOOK_URL")
    if not webhook_url:
        print(f"[alert] {title}: {message}")
        return

    payload = json.dumps({"content": f"**{title}**\n{message}"}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "AQIPrefectBot/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as e:  # a failed alert should not break the pipeline
        print(f"Could not send alert: {e}")


@flow(name="aqi_ml_pipeline", log_prints=True)
def aqi_ml_pipeline():
    try:
        cleaned_csv = clean_aqi_data_task()
        validated_csv = validate_task(cleaned_csv)
        features_paths = build_features_task(validated_csv)
        _, version = train_models_task(features_paths)
        send_alert("AQI pipeline SUCCEEDED", f"New models saved, version {version}")
    except Exception as e:
        send_alert("AQI pipeline FAILED", str(e))
        raise


if __name__ == "__main__":
    aqi_ml_pipeline()
