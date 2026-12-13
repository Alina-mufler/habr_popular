"""Все настройки проекта в одном месте.

Подключения (Postgres, Redis, Kafka, модель эмбеддингов) берутся из .env, остальное — константы проекта.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Пути ---
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_PARQUET = RAW_DIR / "habr_raw.parquet"
PARTS_DIR = RAW_DIR / "collect_parts"
HUBS_PARQUET = RAW_DIR / "hubs_scraped.parquet"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RETRAIN_HISTORY = ARTIFACTS_DIR / "retrain_history.jsonl"  # итоги еженедельных переобучений (для мониторинга)


# --- Подключения ---
def postgres_url() -> str:
    """Собирается при каждом вызове: переменные окружения можно поменять в тестах."""
    user = os.getenv("POSTGRES_USER", "habr")
    password = os.getenv("POSTGRES_PASSWORD", "habr")
    db = os.getenv("POSTGRES_DB", "habr")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_DB = int(os.getenv("REDIS_DB", "0"))

# Celery: очередь задач и результаты — в отдельных базах того же Redis
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", f"redis://{REDIS_HOST}:{REDIS_PORT}/1")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", f"redis://{REDIS_HOST}:{REDIS_PORT}/2")

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "ai-sage/Giga-Embeddings-instruct-480M-0826")

# --- Данные ---
DATE_FROM = "2026-09-01"  # окно публикаций для сбора, UTC
DATE_TO = "2026-11-22"  # включительно
TEST_FROM = "2026-10-26"  # статьи с этой даты идут в test (разбиение по времени)
MATURE_DAYS = 14  # статью собираем, когда ей исполнилось 14 дней: закладки и рейтинг почти набраны

# --- Kafka ---
ARTICLES_TOPIC = "habr.articles.raw"  # ключ сообщения — id статьи, значение — JSON со схемой raw.articles
DLQ_TOPIC = "habr.articles.dlq"  # сообщения, которые не удалось записать в БД
TOPIC_PARTITIONS = 3
CONSUMER_GROUP = "habr-ingest"
MAX_MESSAGE_BYTES = 5 * 1024 * 1024  # самая большая статья ~0.8 МБ JSON, лимит Kafka по умолчанию 1 МБ

# --- Признаки ---
# ceil(слова / 230) совпадает с readingTime Хабра со средней ошибкой 0.7 мин (сент.-нояб. 2026)
WORDS_PER_MINUTE = 230.0
EMBEDDING_DIM = 1024
EMBEDDING_MAX_CHARS = 1200  # сколько символов текста статьи идет в эмбеддинг
PCA_COMPONENTS = 64

# --- Модели ---
# Три таргета регрессии: колонка витрины -> название для отчетов
TARGETS = {
    "favorites_count": "закладки",
    "score": "рейтинг",
    "reading_count": "просмотры",
}

RANDOM_STATE = 42
CV_FOLDS = 4
N_ITER = 6  # итераций RandomizedSearchCV
ALPHA = 0.05  # уровень значимости для гипотез

# --- Еженедельное переобучение (champion / challenger) ---
HOLDOUT_DAYS = 7  # проверочная неделя: самые свежие созревшие статьи
MIN_HOLDOUT_SIZE = 100  # меньше статей — сравнение ненадежно, переобучение пропускается
