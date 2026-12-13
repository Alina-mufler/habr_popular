"""Kafka: сериализация, обход новых ID и полный путь producer -> Kafka -> consumer -> PostgreSQL."""

from __future__ import annotations

import random
import uuid

from kafka import KafkaAdminClient
import numpy as np
import pytest

from src import db, habr_api
from src.config import DLQ_TOPIC, KAFKA_BOOTSTRAP_SERVERS
from src.steps.consume import run_consumer
from src.stream import decode_article, encode_article, ensure_topics, make_consumer, make_producer, send_articles


def test_encode_decode_article_from_parquet_types() -> None:
    article = {"id": np.int64(7), "hubs": np.array(["python", "ai"]), "score": np.float64("nan"), "ok": np.bool_(True)}
    assert decode_article(encode_article(article)) == {"id": 7, "hubs": ["python", "ai"], "score": None, "ok": True}
    with pytest.raises(ValueError):
        decode_article(b'{"title": "no id"}')


def _fake_chunks(published: dict[int, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """collect_chunk без сети: статьи с ID из published, остальные ID — 404."""

    def fake_collect_chunk(_client: object, ids: list[int]) -> tuple[list[dict], dict[int, int]]:
        rows = [{"id": i, "time_published": published[i]} for i in ids if i in published]
        return rows, {200: len(rows), 404: len(ids) - len(rows)}

    monkeypatch.setattr(habr_api, "collect_chunk", fake_collect_chunk)


def test_iter_mature_articles_stops_at_first_young_article(monkeypatch: pytest.MonkeyPatch) -> None:
    mature_before = 1_000
    published = {i: 500 for i in range(100, 160)} | {135: 2_000}  # 135 — еще молодая
    _fake_chunks(published, monkeypatch)
    batches = list(habr_api.iter_mature_articles(None, 100, mature_before, batch_size=10))  # type: ignore[arg-type]
    ids = [r["id"] for batch in batches for r in batch]
    assert ids == list(range(100, 135))  # 136.. не берем, пока 135 не созреет: следующий запуск начнет с 135


def test_iter_mature_articles_stops_at_unissued_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_chunks({i: 500 for i in range(100, 125)}, monkeypatch)
    batches = list(habr_api.iter_mature_articles(None, 100, 1_000, batch_size=10, max_missing=30))  # type: ignore[arg-type]
    assert sum(len(b) for b in batches) == 25
    assert len(batches) == 6  # 3 пачки со статьями + 3 пустых подряд (30 ID без ответа 200)


@pytest.fixture
def kafka_topic() -> str:
    try:
        admin = KafkaAdminClient(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS, request_timeout_ms=3000)
    except Exception:
        pytest.skip("Kafka недоступна")
    topic = f"test.articles.{uuid.uuid4().hex[:8]}"
    ensure_topics()  # рабочий топик и DLQ
    ensure_topics(topics=(topic,))
    yield topic
    admin.delete_topics([topic])
    admin.close()


def test_produce_consume_to_postgres(kafka_topic: str) -> None:
    try:
        db.connect(connect_timeout=3).close()
    except Exception:
        pytest.skip("PostgreSQL недоступен")

    # language='xx' — статьи не пройдут в слой cleaned и не попадут в витрину; id отрицательные и свои на запуск
    base = -random.randint(10_000, 10_000_000) * 10
    ids = [base - i for i in range(1, 5)]
    good = [
        {"id": ids[0], "language": "xx", "title": "t", "time_published": 1_790_000_000, "favorites_count": 3,
         "collected_at": 1_795_000_000},
        {"id": ids[1], "language": "xx", "title": "t2", "time_published": 1_790_000_100},
    ]
    bad = {"id": ids[2], "language": "xx", "time_published": "не число"}  # не запишется -> DLQ
    producer = make_producer()
    send_articles(producer, good + [bad], topic=kafka_topic)
    producer.send(kafka_topic, key=ids[3], value={"title": "без id"})  # не разберется -> DLQ
    producer.flush()
    producer.close()

    group = f"test-group-{uuid.uuid4().hex[:8]}"
    try:
        totals = run_consumer(topic=kafka_topic, group_id=group, idle_exit=5)
        assert (totals["written"], totals["failed"]) == (2, 2)

        with db.connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT id, favorites_count FROM raw.articles WHERE id = ANY(%s) ORDER BY id DESC", (ids,))
            assert cur.fetchall() == [(ids[0], 3), (ids[1], None)]

        dlq_consumer = make_consumer(DLQ_TOPIC, group_id=f"{group}-dlq")
        dlq_keys = set()
        for _ in range(10):
            dlq_keys |= {r.key for recs in dlq_consumer.poll(timeout_ms=1000).values() for r in recs}
            if {str(ids[2]).encode(), str(ids[3]).encode()} <= dlq_keys:
                break
        dlq_consumer.close()
        assert {str(ids[2]).encode(), str(ids[3]).encode()} <= dlq_keys

        # повторная доставка старых данных не затирает свежую статистику
        stale = dict(good[0], favorites_count=1, collected_at=1_794_000_000)
        with db.connect() as conn:
            db.upsert_articles(conn, [stale])
            conn.commit()
            with conn.cursor() as cur:
                cur.execute("SELECT favorites_count FROM raw.articles WHERE id = %s", (ids[0],))
                assert cur.fetchone()[0] == 3
    finally:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM raw.articles WHERE id = ANY(%s)", (ids,))
            conn.commit()
