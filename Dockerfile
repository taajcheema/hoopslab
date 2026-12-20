# =============================================================================
# HoopsLab API — Production Docker Image (HF Spaces / Render Free Tier)
# Pure-JSON NBA inference & Monte Carlo simulation runtime (zero pickle/sklearn).
# =============================================================================

FROM python:3.12-slim

WORKDIR /app

# Install lean pure-JSON API runtime dependencies (zero pickle/sklearn/lightgbm/xgboost)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      "fastapi>=0.115.0,<1.0.0" \
      "uvicorn[standard]>=0.32.0,<1.0.0" \
      "pydantic>=2.9.0,<3.0.0" \
      "pydantic-settings>=2.5.0,<3.0.0" \
      "slowapi>=0.1.9,<1.0.0" \
      "python-dotenv>=1.0.1,<2.0.0" \
      "httpx>=0.27.0,<1.0.0" \
      "numpy>=2.0.0,<3.0.0"

# Copy API server, optional pure-JSON ml helpers, and lightweight JSON data/models
COPY api/ /app/api/
COPY ml/ /app/ml/
COPY data/ /app/data/

# Strip raw training parquet if present in build context and ensure writable runtime dirs
RUN rm -rf /app/data/raw && \
    mkdir -p /app/data/logs /app/data/models /app/data/snapshots/2027 && \
    chmod -R a+rwX /app/data

ENV HOOPSLAB_ROOT=/app \
    PYTHONPATH=/app:/app/api \
    SERVE_UI=false \
    PRIVATE_ACCESS_TOKEN="" \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.app.main:create_app --factory --host 0.0.0.0 --port ${PORT:-7860}"]
