# Pakistan Air Quality – MLOps Pipeline

CS351 Artificial Intelligence semester project, Ghulam Ishaq Khan Institute of Engineering Sciences and Technology (GIKI).
Domain: **Earth & Environmental Intelligence**.

**SmogPulse** – Air Quality Forecasting and Health Guidance for Pakistan.

**Live application:** [smogpulse.vercel.app](https://smogpulse.vercel.app/)

## Introduction and problem statement

Air pollution, particularly PM2.5, is a major problem in Pakistani cities. Current air quality readings alone do not tell users what conditions may be like tomorrow. SmogPulse estimates current PM2.5, predicts an air quality category, and forecasts PM2.5 24 hours ahead. It also provides general category-based health guidance through a web application.

The project combines machine learning with FastAPI, Prefect, DeepChecks, pytest, Docker and GitHub Actions to automate the workflow from raw data to deployment.

Hourly air quality and weather data for Islamabad, Karachi, Lahore, Peshawar and Quetta
(Aug 2021 – Jun 2024), used for three ML tasks:

| Task | Predicts | Trained model |
|---|---|---|
| Regression | PM2.5 right now | Random Forest |
| Classification | AQI category 1–5 (Good … Very Poor) | Random Forest |
| Time series | PM2.5 24 hours later | Decision Tree (depth 5) |

## Dataset and preprocessing

- Source: [Pakistan Air Quality Pollutant Concentrations (Kaggle)](https://www.kaggle.com/datasets/hajramohsin/pakistan-air-quality-pollutant-concentrations), as referenced in the project report. Dataset licence and physical measurement provenance have not been verified.
- Raw dataset: `data/raw/aqi_with_city.csv`; 123,134 hourly records and 19 columns, from 24 August 2021 to 30 June 2024.
- Five cities: Islamabad, Karachi, Lahore, Peshawar and Quetta.
- Columns: datetime, city, `main_aqi`, eight pollutant concentrations and eight weather variables.
- Cleaning (`src/ingest.py`): parse timestamps, standardize city names, remove missing and duplicate records, enforce humidity bounds and non-negative rainfall/pollutant values, cap pollutants at their 99.9th percentile, and sort by city and datetime.
- The supplied dataset had no missing values or duplicate rows. The cleaned dataset retains 123,134 rows and is saved to `data/processed/cleaned_aqi.csv`. Missing hourly timestamps remain a separate data-quality issue.

### Air quality categories

The classification target is `main_aqi` (categories 1–5). The web application also uses these PM2.5 bands for displaying pollution levels; these are not a conventional 0–500 AQI scale.

| Category | Label | PM2.5 (µg/m³) display band | Share of classification dataset |
|---|---|---|---:|
| 1 | Good | < 10 | 1.4% |
| 2 | Fair | 10 to < 25 | 9.6% |
| 3 | Moderate | 25 to < 50 | 19.0% |
| 4 | Poor | 50 to < 75 | 21.8% |
| 5 | Very Poor | ≥ 75 | 48.2% |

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
.github/workflows/      GitHub Actions CI/CD workflow
Dockerfile              builds the FastAPI service image
requirements.txt        local development dependencies
pyproject.toml           deployed runtime dependencies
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

## ML experiments and comparison

`src/selecting.py` compares candidate models against baselines. `src/train.py` trains the selected models, evaluates them and saves timestamped model files. Experiment results, final metrics and plots are stored in `reports/`. The following tables summarize the local test results recorded in the project report.

### Regression – current PM2.5

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Mean baseline | 87.37 | 138.20 | 0.0000 |
| Decision Tree (depth 15) | 19.32 | 35.11 | 0.9355 |
| **Random Forest (final, max 4,096 leaves)** | **15.40** | **26.18** | **0.9641** |

### Classification – air quality category

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority-class baseline | 48.21% | 0.1301 |
| Decision Tree (depth 10) | 52.72% | 0.4298 |
| **Random Forest (final, max 4,096 leaves)** | **69.59%** | **0.6449** |

Macro-F1 gives equal weight to each class and is important because the dataset is imbalanced. The reported confusion matrix shows that many mistakes occur between neighboring categories; for example, 1,023 Poor readings were predicted as Very Poor.

### Time series – PM2.5 24 hours ahead

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence baseline (current PM2.5) | **41.77** | 85.76 | 0.6459 |
| Random Forest | 43.07 | 80.04 | 0.6916 |
| **Decision Tree (final, depth 5)** | 42.38 | **79.92** | **0.6925** |

The depth-5 tree was selected for its lowest RMSE and highest R² among the reported forecast candidates. Its MAE is slightly worse than the persistence baseline, so it does not outperform the baseline on every metric. MAE and RMSE for PM2.5 are expressed in µg/m³.

## Complete methodology

```mermaid
flowchart LR
    A[Raw hourly data] --> B[Cleaning]
    B --> C[DeepChecks validation]
    C --> D[Feature engineering]
    D --> E[Train and evaluate models]
    E --> F[Timestamped model files]
    E --> G[Metrics and plots]
    F --> H[Automated tests]
    H --> I[Docker build and smoke tests]
    I --> J[Vercel deployment]
```

## System architecture

```mermaid
flowchart TD
    U[User] --> W[Web frontend]
    W -->|Prediction requests| A[FastAPI service]
    A -->|Predictions| W
    A --> H[Shared model-loading helper]
    H --> M[(Versioned models)]
    R[(Raw dataset)] --> P[Prefect training flow]
    P --> C[Cleaning and validation]
    C --> F[Feature engineering]
    F --> T[Model training and evaluation]
    T --> M
    T --> Q[(Metrics and plots)]
    P --> N[Discord notifications]
```

### FastAPI prediction service

The service in `api/api.py` loads the latest saved models on startup and reuses them for predictions instead of loading them on every request. Shared feature lists and model-loading utilities are maintained in `src/helper.py`.

| Function | Input / output |
|---|---|
| Homepage (`/`) | Serves the web application |
| Health check (`/health`) | Service readiness |
| Current PM2.5 | Numeric weather and gas features in JSON; estimated PM2.5 |
| AQI category | Numeric weather and calendar features in JSON; category 1–5 |
| 24-hour forecast | Recent PM2.5 and weather features in JSON; forecast PM2.5 |
| Batch prediction | Uploaded file; CSV results |

The frontend (`frontend/index.html`) provides form inputs, pasted JSON and file uploads, example inputs for all five cities, prediction results and category-based health guidance. The report documents HTTP 422 validation responses for invalid cities and humidity above 100%.

## Prefect orchestration

The training flow is implemented in `flows/ml_pipeline.py`:

```mermaid
flowchart LR
    A[Ingest and clean] --> B[Validate data]
    B --> C[Build features]
    C --> D[Train and evaluate]
    D --> E[Save versioned models and metrics]
    E --> F[Success notification]
    A -. failure .-> G[Failure notification]
    B -. failure .-> G
    C -. failure .-> G
    D -. failure .-> G
    E -. failure .-> G
```

Each major processing step is a separate task. The workflow includes configured retries, error handling and conditional success/failure Discord notifications, as described in the report. Model versions are retained through timestamped filenames. The Discord webhook is read from `DISCORD_WEBHOOK_URL`, rather than hardcoded.

## Automated testing and data validation

- `src/validate.py` runs DeepChecks before model training to check the cleaned data.
- The `tests/` directory contains data integrity, train/test drift, model-metric and API tests run through pytest. Calendar fields are excluded from the reported drift check.
- CI/CD executes the checks before deployment so that failures can block a release.
- The API tests check valid prediction responses and input validation; invalid city and humidity values above 100% are documented as rejected with HTTP 422.

| Performance check | Minimum threshold | Reported final test score |
|---|---:|---:|
| Regression R² | 0.85 | 0.9641 |
| Classification macro-F1 | 0.45 | 0.6449 |
| Forecast R² | 0.60 | 0.6925 |

All three reported final scores exceed the stated thresholds.

## Getting started — run SmogPulse locally

### 1. Prerequisites

Install [Git](https://git-scm.com/downloads) and [Python 3.11](https://www.python.org/downloads/) for local development. Ensure they are available in your terminal. An internet connection is needed to clone the repository and install dependencies. Docker is only needed if you choose the container-based approach below.

### 2. Clone the repository

Open PowerShell, Command Prompt, or a terminal on macOS/Linux and run:

```bash
git clone https://github.com/Rayyan-Arif/SmogPulse.git
cd SmogPulse
```

Run the remaining commands from this project root (the folder containing `requirements.txt`).

### 3. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

**macOS/Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Choose only the commands for your operating system and shell. If PowerShell blocks activation, use Command Prompt instead, or run commands using `.\.venv\Scripts\python.exe` in place of `python`. If the Python launcher is unavailable, use the installed Python 3.11 executable.

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Prepare the data and train the models

The raw dataset is expected at `data/raw/aqi_with_city.csv`. If it is missing, restore it from the project repository or the dataset source listed above before starting training.

Run the complete Prefect pipeline to clean and validate the data, generate features, train and evaluate the models, and save model artifacts:

```bash
python -m flows.ml_pipeline
```

Wait for the pipeline to finish successfully before starting the application. If compatible saved models are already present in `models/`, you can try starting the API directly and run the pipeline if model loading fails.

Discord notifications are optional for local use; to enable them, set the `DISCORD_WEBHOOK_URL` environment variable before running the pipeline. Keep the webhook private. Vercel deployment credentials are not needed to start the local API.

### 6. Start the local application

```bash
python -m uvicorn api.api:app --host 127.0.0.1 --port 8000 --reload
```

Keep this terminal running and open one of the following in your browser:

| URL | Purpose |
|---|---|
| [http://localhost:8000](http://localhost:8000) | SmogPulse web application |
| [http://localhost:8000/health](http://localhost:8000/health) | API health check |

Select a city or a provided example, enter the required readings, and submit a prediction. The frontend is served by FastAPI, so no separate frontend server is required. Press `Ctrl+C` in the terminal to stop the server.

### 7. Run tests and experiments (optional)

From the project root, with the virtual environment activated and model artifacts available:

```bash
python -m pytest -v
python -m src.selecting
```

The first command runs automated tests; the second compares candidate models and writes experiment results. Model comparison is not required to launch the web application.

### Troubleshooting

| Issue | What to check |
|---|---|
| Python command not found | Install Python 3.11 and reopen the terminal. |
| Missing Python package | Activate the virtual environment and rerun dependency installation. |
| Dataset or model file not found | Confirm you are in the project root, check the raw CSV path, and run the Prefect pipeline. |
| Port 8000 already in use | Stop the other process or start Uvicorn with `--port 8001` and open `http://localhost:8001`. |
| Opening the page fails | Keep Uvicorn running and check the terminal output and `/health`. |

For an alternative Docker-based local setup, follow the containerization instructions below.

## Containerization workflow

Docker packages the FastAPI service and model artifacts into a reproducible image. The root `Dockerfile` is used for local runs and CI checks.

```mermaid
flowchart LR
    A[API source and model artifacts] --> B[Dockerfile]
    B --> C[Docker build]
    C --> D[API image]
    D --> E[Running container on port 8000]
```

With Docker installed and running, execute the following from the cloned repository root. Ensure the required saved model artifacts are available (run the training pipeline above if needed). Build and run the FastAPI container:

```bash
docker build -t aqi-api .
docker run -p 8000:8000 aqi-api
```

Open [http://localhost:8000](http://localhost:8000) in your browser. Press `Ctrl+C` to stop the foreground container.

The CI workflow builds the image, starts a container and checks `/health` and `/`. The container provides a consistent runtime environment for the prediction service and its saved models.

## GitHub Actions CI/CD

```mermaid
flowchart LR
    A[Push to main] --> B[Code compilation check]
    B --> C[Prefect training and data validation]
    C --> D[pytest checks]
    D --> E[Docker build and smoke tests]
    E --> F[Deploy to Vercel]
```

| Stage | Automated work |
|---|---|
| Code checks | Python `compileall` syntax and compilation checks |
| Data and training | Ingest, validate, engineer features, train and evaluate models |
| Automated tests | DeepChecks, metric checks and API tests using pytest |
| Container checks | Build and start the Docker image; check `/health` and `/` |
| Deployment | Deploy the FastAPI application and frontend to Vercel after the preceding checks pass |

A failure in the preceding stages blocks deployment according to the documented workflow. CI/CD removes the need to perform each release step manually and makes checks repeatable. Manual and automated deployment durations were not recorded, so no numerical speed improvement is claimed.

Discord alerts: set the `DISCORD_WEBHOOK_URL` environment variable (and add it as a GitHub
secret for CI/CD).

GitHub Actions deploys `main` to Vercel after the training, pytest, and Docker checks pass.
Set `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`, and `VERCEL_TOKEN` in GitHub Actions secrets.
The deployed FastAPI app uses Python 3.12 and the runtime dependencies in `pyproject.toml`.

## Observations

- **Best-performing models:** Random Forest was selected for regression and classification, while the depth-5 Decision Tree was selected for forecasting based on the reported RMSE and R².
- **Data quality:** Although there are no nulls or duplicate rows, the hourly timeline contains gaps. Lahore is missing 362 hourly observations and each other city is missing 386, according to the report. Raw PM2.5 reaches 1,965 µg/m³, and categories are imbalanced. Timestamp gaps need particular care when constructing lag features.
- **Overfitting:** The regression Random Forest has train/test R² of 0.9892/0.9641. The classification Random Forest has train/test macro-F1 of 0.8399/0.6449, showing a larger generalization gap. The unlimited-depth forecasting tree has train/test R² of 1.0000/0.2804, demonstrating severe overfitting.
- **Underfitting and model complexity:** Simpler baselines and the depth-10 classification tree have lower predictive scores than the selected models. These results suggest limitations in model capacity or available features; lower test performance alone does not establish underfitting. The depth-5 forecasting tree (train/test R² 0.5898/0.6925) trades training fit for better held-out forecast performance.
- **Deployment speed:** The CI/CD workflow automates manual release steps, but elapsed-time savings were not measured.
- **Reliability:** Separate Prefect tasks, configured retries, validation and conditional alerts help isolate problems and reduce manual intervention.

## Limitations and future work

### Current limitations

- Random splits for regression and classification may overestimate performance because adjacent hourly observations are correlated. Forecast evaluation uses a chronological split.
- The dataset covers only five cities and ends in June 2024. The source type of pollutant measurements has not been verified.
- Weather-only classification is less informative than a model that has access to pollutants; category confusion remains significant.
- Health guidance is general information, not medically validated advice.

### Future work

- Use chronological evaluation for all predictive tasks and expand the dataset with verified ground-sensor data and additional cities.
- Compare gradient boosting or LSTM models; extend the forecast horizon and incorporate forecasted weather.
- Monitor drift on live requests and trigger retraining when appropriate.
- Benchmark image sizes, deployment durations and prediction latency.

## Team contributions

| Team member | Contribution (as listed in the project report) |
|---|---|
| Muntaha Ahmed Ansari | Dataset selection, cleaning, report and automated ML testing |
| Rayyan Arif | FastAPI, Dockerfile, CI/CD, error handling, retries and notifications |
| Abdul Rehman | Feature engineering and model training |
| Hamza Ali | ML experiments, observations and model selection |

**Project report:** `SmogPulse_Report.pdf` (accompanying submission document).
