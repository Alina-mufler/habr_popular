"""Unit- и integration-тесты для Redis Online Feature Store и слоев PostgreSQL."""

from __future__ import annotations

import psycopg
import pytest

from src.config import postgres_url
from src.online_store import HUB_KEY_PREFIX, OnlineFeatureStore


class _FakePipeline:
    def __init__(self, storage: dict[str, dict[str, str]]) -> None:
        self._storage = storage
        self._keys: list[str] = []

    def hgetall(self, key: str) -> None:
        self._keys.append(key)

    def execute(self) -> list[dict[str, str]]:
        return [self._storage.get(k, {}) for k in self._keys]


class _FakeRedis:
    def __init__(self, storage: dict[str, dict[str, str]]) -> None:
        self._storage = storage

    def ping(self) -> bool:
        return True

    def pipeline(self) -> _FakePipeline:
        return _FakePipeline(self._storage)


def test_compute_hub_features_unit() -> None:
    fake = _FakeRedis(
        {
            f"{HUB_KEY_PREFIX}postgresql": {
                "alias": "postgresql",
                "title": "PostgreSQL",
                "subscribers": "108000",
                "rating": "84.55",
            },
            f"{HUB_KEY_PREFIX}sql": {
                "alias": "sql",
                "title": "SQL",
                "subscribers": "251000",
                "rating": "37.32",
            },
        }
    )
    store = OnlineFeatureStore(client=fake)  # type: ignore[arg-type]
    matched, feats = store.compute_hub_features(["postgresql", "sql", "unknown_hub"])
    assert len(matched) == 2
    assert feats["min_hub_subscribers"] == 108_000
    assert feats["max_hub_subscribers"] == 251_000
    assert feats["sum_hub_subscribers"] == 359_000
    assert feats["min_hub_rating"] == pytest.approx(37.32)
    assert feats["max_hub_rating"] == pytest.approx(84.55)
    assert feats["avg_hub_rating"] == pytest.approx(60.94, abs=0.01)

    empty_matched, empty_feats = store.compute_hub_features(["missing"])
    assert empty_matched == []
    assert empty_feats["max_hub_subscribers"] == 0


def test_redis_online_feature_store_integration() -> None:
    store = OnlineFeatureStore()
    if not store.ping():
        pytest.skip("Redis недоступен")

    stats = store.materialize_from_postgres(articles_limit=10)
    assert stats["hubs_materialized"] > 0
    assert stats["articles_materialized"] == 10

    hubs = store.list_all_hubs(limit=50)
    assert len(hubs) > 0
    matched, feats = store.compute_hub_features(["postgresql", "sql"])
    assert len(matched) >= 1
    assert feats["max_hub_subscribers"] > 0

    assert store.get_article_features(-999999) is None
    with psycopg.connect(postgres_url()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM features.articles_ml ORDER BY id DESC LIMIT 1;")
            latest_id = int(cur.fetchone()[0])
    art = store.get_article_features(latest_id)
    assert art is not None
    assert art["id"] == latest_id


def test_postgres_layers_and_loader_integration() -> None:
    try:
        conn = psycopg.connect(postgres_url(), connect_timeout=3)
    except Exception:
        pytest.skip("PostgreSQL недоступен")

    with conn:
        with conn.cursor() as cur:
            for rel in (
                "raw.articles",
                "raw.hubs_scraped",
                "cleaned.articles",
                "enriched.articles",
                "features.articles_ml",
            ):
                cur.execute(f"SELECT COUNT(*) FROM {rel};")
                assert int(cur.fetchone()[0]) > 0

            cur.execute("SELECT COUNT(embedding) FROM features.articles_ml;")
            assert int(cur.fetchone()[0]) > 0

    from src.features import EMBEDDING_COLS, load_ml_dataset

    df = load_ml_dataset()
    assert len(df) > 100
    assert EMBEDDING_COLS[0] in df.columns
    assert EMBEDDING_COLS[-1] in df.columns


def test_text_features_match_sql() -> None:
    """Формулы reading_time / кода / заголовков в SQL (enriched.*) совпадают с src/text.py."""
    from src.text import extract_text_features

    try:
        conn = psycopg.connect(postgres_url(), connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL недоступен")

    samples = [
        "# Заголовок\nПервый абзац с неразрывным пробелом.\n\n## Второй\n[code]\nSELECT 1;\n[/code]\n",
        "Текст без заголовков, но с ```python\nprint(1)\n``` и\tтабуляцией " * 50,
        "",
    ]
    with conn, conn.cursor() as cur:
        cur.execute("SELECT md FROM (SELECT text_markdown AS md FROM raw.articles ORDER BY id LIMIT 200) AS t;")
        samples += [row[0] for row in cur.fetchall()]
        for md in samples:
            cur.execute(
                "SELECT enriched.reading_time_minutes(%s), enriched.count_code_blocks(%s), enriched.count_headings(%s);",
                (md, md, md),
            )
            rt, code, heads = cur.fetchone()
            py = extract_text_features(md)
            assert (rt, code, heads) == (py["reading_time"], py["code_blocks_count"], py["headings_count"]), md[:200]
