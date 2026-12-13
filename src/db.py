"""Работа с PostgreSQL: подключение и запись статей, хабов и эмбеддингов.

Upsert статей общий для загрузки из parquet (steps/load_raw.py) и Kafka consumer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable

import pandas as pd
import psycopg

from src.config import postgres_url


def connect(**kwargs: Any) -> psycopg.Connection:
    return psycopg.connect(postgres_url(), **kwargs)


# ---------------------------------------------------------------- конвертеры значений pandas -> SQL


def to_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if x is not None]
    if hasattr(val, "tolist"):
        return [str(x) for x in val.tolist() if x is not None]
    return []


def to_int_or_none(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    return int(val)


def to_str_or_none(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    return str(val)


def to_bool_or_none(val: Any) -> bool | None:
    if val is None or pd.isna(val):
        return None
    return bool(val)


def to_timestamp_or_none(val: Any) -> datetime | None:
    ts = to_int_or_none(val)
    return datetime.fromtimestamp(ts, tz=timezone.utc) if ts is not None else None


# ---------------------------------------------------------------- raw.articles

ARTICLE_UPSERT_SQL = """
    INSERT INTO raw.articles (
        id, language, url, title, lead_markdown, text_markdown, author, author_alias,
        time_published, hubs, hub_titles, is_corporative, flows, tags,
        reading_time, format, complexity,
        reading_count, score, votes_count, votes_plus, votes_minus,
        favorites_count, comments_count, collected_at
    ) VALUES (
        %s, %s, %s, %s, %s, %s, %s, %s,
        %s, %s, %s, %s, %s, %s,
        %s, %s, %s,
        %s, %s, %s, %s, %s,
        %s, %s, %s
    )
    ON CONFLICT (id) DO UPDATE SET
        reading_count = EXCLUDED.reading_count,
        score = EXCLUDED.score,
        votes_count = EXCLUDED.votes_count,
        votes_plus = EXCLUDED.votes_plus,
        votes_minus = EXCLUDED.votes_minus,
        favorites_count = EXCLUDED.favorites_count,
        comments_count = EXCLUDED.comments_count,
        collected_at = EXCLUDED.collected_at,
        loaded_at = NOW()
    -- повторная доставка или переигрывание старых данных не затирает более свежую статистику
    WHERE raw.articles.collected_at IS NULL
       OR EXCLUDED.collected_at IS NULL
       OR EXCLUDED.collected_at >= raw.articles.collected_at
"""


def article_params(r: dict[str, Any]) -> tuple[Any, ...]:
    """Статья (строка parquet или сообщение Kafka) -> параметры ARTICLE_UPSERT_SQL."""
    return (
        int(r["id"]),
        to_str_or_none(r.get("language")),
        to_str_or_none(r.get("url")),
        to_str_or_none(r.get("title")),
        to_str_or_none(r.get("lead_markdown")),
        to_str_or_none(r.get("text_markdown")),
        to_str_or_none(r.get("author")),
        to_str_or_none(r.get("author_alias")),
        to_int_or_none(r.get("time_published")),
        to_str_list(r.get("hubs")),
        to_str_list(r.get("hub_titles")),
        to_bool_or_none(r.get("is_corporative")),
        to_str_list(r.get("flows")),
        to_str_list(r.get("tags")),
        to_int_or_none(r.get("reading_time")),
        to_str_or_none(r.get("format")),
        to_str_or_none(r.get("complexity")),
        to_int_or_none(r.get("reading_count")),
        to_int_or_none(r.get("score")),
        to_int_or_none(r.get("votes_count")),
        to_int_or_none(r.get("votes_plus")),
        to_int_or_none(r.get("votes_minus")),
        to_int_or_none(r.get("favorites_count")),
        to_int_or_none(r.get("comments_count")),
        to_timestamp_or_none(r.get("collected_at")),
    )


def upsert_articles(conn: psycopg.Connection, articles: Iterable[dict[str, Any]]) -> int:
    """Вставляет новые статьи и обновляет статистику уже известных. Коммит — на вызывающей стороне."""
    params = [article_params(a) for a in articles]
    with conn.cursor() as cur:
        cur.executemany(ARTICLE_UPSERT_SQL, params)
    return len(params)


def truncate_articles(conn: psycopg.Connection) -> None:
    """Удаляет статьи и производную витрину (вместе с эмбеддингами)."""
    with conn.cursor() as cur:
        cur.execute("TRUNCATE raw.articles, features.articles_ml;")


def articles_summary(conn: psycopg.Connection) -> tuple[int, int | None, int | None]:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*), MIN(time_published), MAX(time_published) FROM raw.articles;")
        total, ts_min, ts_max = cur.fetchone()
    return int(total), ts_min, ts_max


# ---------------------------------------------------------------- raw.hubs_scraped


def upsert_hubs(conn: psycopg.Connection, hubs: pd.DataFrame) -> int:
    sql = """
        INSERT INTO raw.hubs_scraped (alias, title, subscribers, rating)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (alias) DO UPDATE SET
            title = EXCLUDED.title,
            subscribers = EXCLUDED.subscribers,
            rating = EXCLUDED.rating,
            scraped_at = NOW();
    """
    records = [(r.alias, r.title, int(r.subscribers), float(r.rating)) for r in hubs.itertuples(index=False)]
    with conn.cursor() as cur:
        cur.executemany(sql, records)
        cur.execute("SELECT COUNT(*) FROM raw.hubs_scraped;")
        return int(cur.fetchone()[0])


# ---------------------------------------------------------------- features.articles_ml


def refresh_features(
    conn: psycopg.Connection, date_from: datetime | None = None, date_to: datetime | None = None
) -> int:
    """Пересобирает витрину features.articles_ml из слоя enriched (SQL-функция из layers.sql).
    С датами — только статьи, опубликованные в этом диапазоне (так делает consumer Kafka)."""
    with conn.cursor() as cur:
        cur.execute("SELECT features.refresh_articles_ml(%s, %s);", (date_from, date_to))
        return int(cur.fetchone()[0])


def max_article_id(conn: psycopg.Connection) -> int | None:
    with conn.cursor() as cur:
        cur.execute("SELECT MAX(id) FROM raw.articles;")
        value = cur.fetchone()[0]
    return int(value) if value is not None else None


def fetch_articles_for_embedding(conn: psycopg.Connection, force: bool = False) -> list[dict[str, Any]]:
    """Статьи витрины без эмбеддинга (или все при force) с полями для текста эмбеддинга."""
    where = "" if force else "WHERE f.embedding IS NULL"
    with conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT f.id, e.title, e.hubs_info, e.text_markdown, e.tags
            FROM features.articles_ml AS f
            JOIN enriched.articles AS e ON e.id = f.id
            {where}
            ORDER BY f.id;
            """
        )
        cols = [d.name for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def format_vector(vec: Any) -> str:
    return "[" + ",".join(f"{val:.6f}" for val in vec.tolist()) + "]"


def save_embeddings(conn: psycopg.Connection, ids: list[int], vectors: Any) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE features.articles_ml SET embedding = %s::vector WHERE id = %s;",
            [(format_vector(vec), article_id) for vec, article_id in zip(vectors, ids)],
        )


def ensure_embedding_index(conn: psycopg.Connection) -> tuple[int, int]:
    """Создает HNSW-индекс для поиска похожих статей. Возвращает (строк в витрине, с эмбеддингом)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_features_articles_ml_embedding
            ON features.articles_ml USING hnsw (embedding vector_cosine_ops);
            """
        )
        cur.execute("SELECT COUNT(*), COUNT(embedding) FROM features.articles_ml;")
        total, filled = cur.fetchone()
    return int(total), int(filled)
