FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install a CPU-only PyTorch wheel instead of the much larger CUDA build.
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
    --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
RUN pip install --no-cache-dir --timeout 120 --retries 5 -r requirements.txt

COPY models/ ./models/
COPY hospital_clients/ ./hospital_clients/
COPY api/ ./api/
COPY data_validation.py ./
COPY drift_detection.py ./
COPY outputs/deployment/federated_global_autoencoder.pth ./outputs/deployment/
COPY outputs/deployment/deployed_model.json ./outputs/deployment/

RUN mkdir -p /app/data /app/outputs

EXPOSE 8080 8000

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
