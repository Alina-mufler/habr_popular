"""uv run consume — consumer группы habr-ingest: статьи из Kafka -> raw.articles -> витрина.

Каждая пачка: запись в raw.articles (upsert: новые статьи добавляются, у известных обновляется
статистика), пересборка витрины за даты пачки, и только потом коммит offset. Если процесс упадет
до коммита, пачка придет снова — upsert идемпотентен (at-least-once без дублей).
Сообщения, которые не удалось разобрать или записать, уходят в топик habr.articles.dlq.

Несколько экземпляров с одной группой делят между собой 3 партиции топика (в docker compose — 2).
  uv run consume                  работать, пока не остановят (Ctrl+C / SIGTERM)
  uv run consume --idle-exit 30   выйти, если 30 с нет новых сообщений
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import signal
import time
from typing import Any

from kafka import KafkaProducer
from kafka.consumer.fetcher import ConsumerRecord
import psycopg

from src import db
from src.config import ARTICLES_TOPIC, CONSUMER_GROUP, DLQ_TOPIC
from src.stream import decode_article, ensure_topics, make_consumer, make_producer

BAD_DATA_ERRORS = (ValueError, TypeError, KeyError, psycopg.DataError, psycopg.IntegrityError)


def write_articles(conn: psycopg.Connection, articles: list[dict[str, Any]]) -> list[str | None]:
    """Пишет пачку одной транзакцией; если в ней плохие данные — по одной статье.
    Возвращает для каждой статьи None (записана) или текст ошибки."""
    try:
        db.upsert_articles(conn, articles)
        conn.commit()
        return [None] * len(articles)
    except BAD_DATA_ERRORS:
        conn.rollback()
    errors: list[str | None] = []
    for article in articles:
        try:
            db.upsert_articles(conn, [article])
            conn.commit()
            errors.append(None)
        except BAD_DATA_ERRORS as exc:
            conn.rollback()
            errors.append(f"{type(exc).__name__}: {exc}")
    return errors


def process_records(conn: psycopg.Connection, records: list[ConsumerRecord], dlq: KafkaProducer) -> dict[str, int]:
    decoded: list[tuple[ConsumerRecord, dict[str, Any]]] = []
    failed: list[tuple[ConsumerRecord, str]] = []
    for record in records:
        try:
            decoded.append((record, decode_article(record.value)))
        except (ValueError, UnicodeDecodeError) as exc:
            failed.append((record, f"decode: {exc}"))

    errors = write_articles(conn, [article for _, article in decoded])
    written = [article for (_, article), err in zip(decoded, errors) if err is None]
    failed += [(record, err) for (record, _), err in zip(decoded, errors) if err is not None]

    refreshed = 0
    published = [a["time_published"] for a in written if a.get("time_published")]
    if published:
        date_from = datetime.fromtimestamp(min(published), tz=timezone.utc)
        date_to = datetime.fromtimestamp(max(published), tz=timezone.utc)
        refreshed = db.refresh_features(conn, date_from, date_to)
        conn.commit()

    for record, error in failed:
        dlq.send(DLQ_TOPIC, key=record.key.decode("utf-8", "replace") if record.key else None, value={
            "error": error,
            "topic": record.topic,
            "partition": record.partition,
            "offset": record.offset,
            "value": record.value.decode("utf-8", "replace")[:10_000],
        })
    if failed:
        dlq.flush()
    return {"written": len(written), "failed": len(failed), "refreshed": refreshed}


def run_consumer(
    topic: str = ARTICLES_TOPIC, group_id: str = CONSUMER_GROUP, idle_exit: float | None = None
) -> dict[str, int]:
    stop = False

    def request_stop(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)  # docker stop
    ensure_topics()
    consumer = make_consumer(topic, group_id)
    dlq = make_producer()
    totals = {"written": 0, "failed": 0, "refreshed": 0}
    last_message = time.monotonic()
    print(f"Consumer группы {group_id} читает {topic}", flush=True)
    try:
        with db.connect() as conn:
            while not stop:
                batches = consumer.poll(timeout_ms=1000)
                records = [r for part_records in batches.values() for r in part_records]
                if not records:
                    if idle_exit is not None and time.monotonic() - last_message > idle_exit:
                        break
                    continue
                last_message = time.monotonic()
                stats = process_records(conn, records, dlq)
                consumer.commit()  # offset — только после записи в БД
                totals = {k: totals[k] + stats[k] for k in totals}
                partitions = sorted({r.partition for r in records})
                print(f"Партиции {partitions}: записано {stats['written']}, в DLQ {stats['failed']}, "
                      f"витрина +{stats['refreshed']} (всего {totals['written']:,})", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        consumer.close()
        dlq.close()
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description="Consumer Kafka: статьи -> PostgreSQL")
    parser.add_argument("--group", default=CONSUMER_GROUP)
    parser.add_argument("--idle-exit", type=float, help="Выйти, если столько секунд нет сообщений")
    args = parser.parse_args()
    totals = run_consumer(group_id=args.group, idle_exit=args.idle_exit)
    print(f"Consumer остановлен: {totals}")


if __name__ == "__main__":
    main()
