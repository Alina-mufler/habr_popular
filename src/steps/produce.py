"""uv run produce — отправка статей Хабра в Kafka (топик habr.articles.raw).

Источники:
  uv run produce                         новые статьи с API: с последнего ID в raw.articles + 1 и вверх,
                                         только статьи старше 14 дней (их закладки и рейтинг почти набраны)
  uv run produce --min-id 1112829        то же, но с явного ID
  uv run produce --parquet data/raw/habr_raw.parquet
                                         переиграть готовый parquet через Kafka (например, наполнить новую БД)

Записывает в БД не producer, а consumer (uv run consume): так сбор и запись не зависят друг от друга.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src import db
from src.config import MATURE_DAYS
from src.habr_api import HabrClient, iter_mature_articles
from src.stream import ensure_topics, make_producer, send_articles


def produce_from_api(
    min_id: int | None = None, max_ids: int = 20_000, workers: int = 5, delay: float = 0.15
) -> dict[str, Any]:
    """Новые созревшие статьи с API -> Kafka. Возвращает сводку (ее же пишет в лог задача Celery)."""
    if min_id is None:
        with db.connect() as conn:
            last_id = db.max_article_id(conn)
        if last_id is None:
            raise RuntimeError("raw.articles пуста: укажите --min-id или загрузите исторический датасет")
        min_id = last_id + 1
    mature_before = datetime.now(timezone.utc) - timedelta(days=MATURE_DAYS)

    ensure_topics()
    producer = make_producer()
    sent, last_sent = 0, None
    try:
        with HabrClient(workers=workers, delay=delay) as client:
            for batch in iter_mature_articles(client, min_id, int(mature_before.timestamp()), max_ids=max_ids):
                sent += send_articles(producer, batch)
                if batch:
                    last_sent = batch[-1]["id"]
                    print(f"Отправлено {sent:,} статей, последний ID {last_sent}", flush=True)
    finally:
        producer.close()
    return {
        "source": "api",
        "min_id": min_id,
        "last_id": last_sent,
        "sent": sent,
        "mature_before": mature_before.isoformat(),
    }


def produce_from_parquet(path: Path, batch_size: int = 1000) -> dict[str, Any]:
    articles = pd.read_parquet(path).to_dict(orient="records")
    ensure_topics()
    producer = make_producer()
    try:
        for i in range(0, len(articles), batch_size):
            send_articles(producer, articles[i : i + batch_size])
            print(f"Отправлено {min(i + batch_size, len(articles)):,} / {len(articles):,}", flush=True)
    finally:
        producer.close()
    return {"source": str(path), "sent": len(articles)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Отправка статей Хабра в Kafka")
    parser.add_argument("--parquet", type=Path, help="Отправить статьи из parquet вместо API")
    parser.add_argument("--min-id", type=int, help="С какого ID идти по API (по умолчанию — MAX(id) в БД + 1)")
    parser.add_argument("--max-ids", type=int, default=20_000, help="Сколько ID проверить за запуск, не больше")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.15)
    args = parser.parse_args()

    if args.parquet:
        summary = produce_from_parquet(args.parquet)
    else:
        summary = produce_from_api(args.min_id, args.max_ids, args.workers, args.delay)
    print(f"Готово: {summary}")


if __name__ == "__main__":
    main()
