"""Kafka (kafka-python, как в уроке 69): топики, producer и consumer статей.

Топик habr.articles.raw: ключ — id статьи, значение — JSON со схемой raw.articles.
Одинаковый ключ -> одна партиция, поэтому обновления одной статьи обрабатываются по порядку,
а 3 партиции позволяют делить работу между consumer'ами одной группы.
"""

from __future__ import annotations

import json
import math
from typing import Any

from kafka import KafkaAdminClient, KafkaConsumer, KafkaProducer, TopicPartition
from kafka.admin import NewTopic
from kafka.errors import TopicAlreadyExistsError
from kafka.serializer import Serializer

from src.config import (
    ARTICLES_TOPIC,
    CONSUMER_GROUP,
    DLQ_TOPIC,
    KAFKA_BOOTSTRAP_SERVERS,
    MAX_MESSAGE_BYTES,
    TOPIC_PARTITIONS,
)


def to_jsonable(value: Any) -> Any:
    """Значение из parquet/numpy -> обычный тип Python для JSON (массивы -> списки, NaN -> None)."""
    if hasattr(value, "tolist"):  # numpy-массив или numpy-скаляр
        value = value.tolist()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    return value


def encode_article(article: dict[str, Any]) -> bytes:
    return json.dumps({k: to_jsonable(v) for k, v in article.items()}, ensure_ascii=False).encode("utf-8")


def decode_article(raw: bytes) -> dict[str, Any]:
    """JSON -> статья. ValueError, если сообщение не похоже на статью (такие уходят в DLQ)."""
    article = json.loads(raw.decode("utf-8"))
    if not isinstance(article, dict) or not isinstance(article.get("id"), int):
        raise ValueError("в сообщении нет целого поля id")
    return article


class KeySerializer(Serializer):
    """id статьи -> байты (в kafka-python 3 сериализаторы — классы, а не лямбды)."""

    def serialize(self, topic: str, headers: list, data: Any) -> bytes | None:
        return None if data is None else str(data).encode("utf-8")


class ArticleSerializer(Serializer):
    def serialize(self, topic: str, headers: list, data: Any) -> bytes:
        return encode_article(data)


def ensure_topics(
    bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS, topics: tuple[str, ...] = (ARTICLES_TOPIC, DLQ_TOPIC)
) -> None:
    """Создает топики, если их еще нет (автосоздание в брокере выключено)."""
    admin = KafkaAdminClient(bootstrap_servers=bootstrap_servers, client_id="habr-admin")
    try:
        missing = [t for t in topics if t not in set(admin.list_topics())]
        if missing:
            config = {"max.message.bytes": str(MAX_MESSAGE_BYTES)}
            admin.create_topics([NewTopic(t, TOPIC_PARTITIONS, 1, topic_configs=config) for t in missing])
    except TopicAlreadyExistsError:  # создал параллельный процесс
        pass
    finally:
        admin.close()


def make_producer(bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS) -> KafkaProducer:
    """acks=all — сообщение считается отправленным, когда брокер его сохранил."""
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        key_serializer=KeySerializer(),
        value_serializer=ArticleSerializer(),
        acks="all",
        compression_type="gzip",
        linger_ms=50,
        max_request_size=MAX_MESSAGE_BYTES,
    )


def make_consumer(
    topic: str = ARTICLES_TOPIC, group_id: str = CONSUMER_GROUP, bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS
) -> KafkaConsumer:
    """Ручной коммит: offset фиксируется только после записи пачки в БД (at-least-once).
    Значение не десериализуется здесь: битое сообщение не должно останавливать чтение партиции."""
    return KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        client_id=f"{group_id}-consumer",
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        max_poll_records=200,
        max_partition_fetch_bytes=MAX_MESSAGE_BYTES,
        fetch_max_bytes=MAX_MESSAGE_BYTES * 2,
    )


def send_articles(producer: KafkaProducer, articles: list[dict[str, Any]], topic: str = ARTICLES_TOPIC) -> int:
    for article in articles:
        producer.send(topic, key=int(article["id"]), value=article)
    producer.flush()
    return len(articles)


def consumer_lag(
    topic: str = ARTICLES_TOPIC, group_id: str = CONSUMER_GROUP, bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS
) -> int:
    """Сколько сообщений топика группа еще не обработала (последний offset минус закоммиченный)."""
    admin = KafkaAdminClient(bootstrap_servers=bootstrap_servers, client_id="habr-admin")
    reader = KafkaConsumer(bootstrap_servers=bootstrap_servers, client_id="habr-lag")
    try:
        committed = admin.list_group_offsets(group_id).get(group_id, {})
        partitions = [TopicPartition(topic, p) for p in sorted(reader.partitions_for_topic(topic) or [])]
        end_offsets = reader.end_offsets(partitions)
        return sum(end_offsets[tp] - (committed[tp].offset if tp in committed else 0) for tp in partitions)
    finally:
        reader.close()
        admin.close()
