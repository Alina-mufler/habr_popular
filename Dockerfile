FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    PYTHONPATH=/app

RUN uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch \
    && uv pip install --system --no-cache \
        fastapi \
        html2text \
        kafka-python \
        "celery[redis]" \
        flower \
        beautifulsoup4 \
        httpx2 \
        scipy \
        pyarrow \
        uvicorn \
        "psycopg[binary]" \
        redis \
        python-dotenv \
        numpy \
        pandas \
        scikit-learn \
        lightgbm \
        xgboost \
        joblib \
        sentence-transformers \
        tqdm

COPY src ./src
COPY api ./api

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
