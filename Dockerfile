# Project 2A: India MF & Stock Risk Watchdog — Production Cloud Run Container
FROM python:3.12-slim

# Prevent Python bytecode clutter & enable instant log flushing in Cloud Run
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Install minimal system runtime needed by OpenMP (XGBoost / SciPy)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (maximizes Docker layer cache speed)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy modular application code, Dark-Mode UI & compact Silver DuckDB Lakehouse
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY data/mf_lakehouse.duckdb ./data/mf_lakehouse.duckdb

EXPOSE 8080

# Single worker maximizes @ttl_cache hit rate & stays comfortably inside 1 GiB free-tier RAM
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]