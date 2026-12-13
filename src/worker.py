"""Celery: фоновые задачи по расписанию (worker + beat, наблюдение — Flower).

    habr.ingest_daily   каждый день 06:00 МСК: новые созревшие статьи с API -> Kafka -> consumer'ы
                        пишут в БД -> эмбеддинги новых статей -> Redis
    habr.refresh_hubs   по понедельникам 04:00: каталог хабов (подписчики, рейтинг) -> витрина -> Redis
    habr.retrain        по понедельникам 08:00: champion / challenger для трех моделей (src/retrain.py)

Запуск локально (Windows: --pool=solo):
    uv run celery -A src.worker worker --pool=solo -l info
    uv run celery -A src.worker beat -l info
    uv run celery -A src.worker flower          # http://localhost:5555
Разовый запуск задачи: uv run celery -A src.worker call habr.retrain

Шаги импортируются внутри задач: beat и Flower тоже загружают этот модуль, и им не нужны torch и модели.
"""

from __future__ import annotations

from contextlib import contextmanager
import time
from typing import Any, Iterator

from celery import Celery
from celery.schedules import crontab
from kafka.errors import KafkaError
import psycopg
import redis

from src.config import CELERY_BROKER_URL, CELERY_RESULT_BACKEND
from src.online_store import get_redis_client

app = Celery("habr", broker=CELERY_BROKER_URL, backend=CELERY_RESULT_BACKEND)
app.conf.update(
    timezone="Europe/Moscow",
    task_track_started=True,  # в Flower виден статус STARTED
    worker_send_task_events=True,  # события задач для Flower
    task_send_sent_event=True,
    task_acks_late=True,  # задача подтверждается после выполнения: упавший worker не теряет ее
    worker_prefetch_multiplier=1,
    task_time_limit=4 * 3600,
    broker_transport_options={"visibility_timeout": 5 * 3600},  # больше лимита задачи, иначе Redis выдаст ее повторно
    result_expires=30 * 24 * 3600,
    broker_connection_retry_on_startup=True,
    worker_redirect_stdouts_level="INFO",  # print() из шагов — обычные INFO-строки лога
    beat_schedule={
        "ingest-daily": {"task": "habr.ingest_daily", "schedule": crontab(hour=6, minute=0)},
        "refresh-hubs-weekly": {"task": "habr.refresh_hubs", "schedule": crontab(hour=4, minute=0, day_of_week="mon")},
        "retrain-weekly": {"task": "habr.retrain", "schedule": crontab(hour=8, minute=0, day_of_week="mon")},
    },
)

# временные сбои внешних сервисов — повторить позже; ошибки в коде и данных — нет
RETRY_ON = (ConnectionError, TimeoutError, psycopg.OperationalError, redis.ConnectionError, KafkaError)
RETRY = {"autoretry_for": RETRY_ON, "retry_backoff": 600, "max_retries": 3}


@contextmanager
def single_run(name: str, timeout: int = 4 * 3600) -> Iterator[bool]:
    """Блокировка в Redis: одна и та же задача не выполняется дважды одновременно (beat + ручной запуск)."""
    lock = get_redis_client().lock(f"habr:lock:{name}", timeout=timeout)
    acquired = lock.acquire(blocking=False)
    try:
        yield acquired
    finally:
        if acquired:
            lock.release()


def wait_for_consumers(timeout: float = 1800, poll: float = 10) -> int:
    """Ждет, пока consumer'ы запишут в БД все отправленное (lag группы = 0)."""
    from src.stream import consumer_lag

    deadline = time.monotonic() + timeout
    while (lag := consumer_lag()) > 0:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Consumer'ы не успели обработать сообщения: lag={lag}. Запущены ли они?")
        time.sleep(poll)
    return lag


@app.task(name="habr.ingest_daily", **RETRY)
def ingest_daily(max_ids: int = 20_000) -> dict[str, Any]:
    from src.steps.embed import embed_articles
    from src.steps.materialize import materialize
    from src.steps.produce import produce_from_api

    with single_run("ingest_daily") as acquired:
        if not acquired:
            return {"skipped": "задача уже выполняется"}
        produced = produce_from_api(max_ids=max_ids)
        wait_for_consumers()
        return {"produced": produced, "embedded": embed_articles(), "materialized": materialize()}


@app.task(name="habr.refresh_hubs", **RETRY)
def refresh_hubs() -> dict[str, Any]:
    from src.steps.materialize import materialize
    from src.steps.scrape_hubs import refresh_hubs as scrape_and_refresh

    with single_run("refresh_hubs") as acquired:
        if not acquired:
            return {"skipped": "задача уже выполняется"}
        return {"hubs": scrape_and_refresh(), "materialized": materialize()}


@app.task(name="habr.retrain", **RETRY)
def retrain(today: str | None = None) -> list[dict[str, Any]] | dict[str, str]:
    from datetime import date

    from src.steps.retrain import retrain_all

    with single_run("retrain") as acquired:
        if not acquired:
            return {"skipped": "задача уже выполняется"}
        return retrain_all(date.fromisoformat(today) if today else None)
