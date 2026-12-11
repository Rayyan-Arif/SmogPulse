FROM python:3.11-slim

WORKDIR /app

# only the packages the API needs (no prefect / deepchecks -> smaller image)
RUN pip install --no-cache-dir pandas==2.1.4 numpy==1.26.4 scikit-learn==1.3.2 joblib==1.4.2 \
    fastapi==0.115.6 uvicorn==0.32.1 python-multipart==0.0.20

COPY src/ ./src/
COPY api/ ./api/
COPY frontend/ ./frontend/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "api.api:app", "--host", "0.0.0.0", "--port", "8000"]
