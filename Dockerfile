FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROJECT_ROOT=/app \
    BACKEND_HOST=0.0.0.0

WORKDIR /app

# System libraries required by OpenCV and video encoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy backend source, config metadata, and evaluation JSONs (no raw datasets or weights)
COPY src/ /app/src/
COPY configs/ /app/configs/
COPY samples/ /app/samples/
COPY outputs/baseline_val_metrics.json /app/outputs/baseline_val_metrics.json
COPY outputs/model_val_binary_metrics.json /app/outputs/model_val_binary_metrics.json
COPY outputs/model_test_metrics.json /app/outputs/model_test_metrics.json
COPY outputs/hsv_config.json /app/outputs/hsv_config.json

RUN mkdir -p /app/outputs/models /app/outputs/jobs /app/outputs/uploads

EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.backend.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
