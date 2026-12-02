FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /mlflow

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "mlflow>=3.5.0,<4.0.0" "psycopg[binary]>=3.2.6"

COPY start.py /mlflow/start.py

RUN mkdir -p /mlflow/artifacts

EXPOSE 5000

CMD ["python", "/mlflow/start.py"]
