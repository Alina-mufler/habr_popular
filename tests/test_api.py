"""Integration-тесты FastAPI REST API и веб-интерфейса Vue 3."""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np
import psycopg
import pytest

from api import main as api_main
from src.config import TARGETS, postgres_url
from src.features import EMBEDDING_DIM, parse_pgvector


class _StubEmbedder:
    """Быстрая заглушка эмбеддера на базе реального 1024-d вектора из features.articles_ml."""

    def __init__(self, vector: np.ndarray) -> None:
        self._vector = vector

    def encode(self, texts: list[str], **_: object) -> np.ndarray:
        return np.vstack([self._vector for _ in texts])


@pytest.fixture(scope="module")
def client() -> TestClient:
    svc = api_main.service
    if not all(svc.registry.versions(target) for target in TARGETS):
        pytest.skip("В реестре artifacts/models/ нет моделей: запустите uv run train")
    if not (svc.check_postgres() and svc.feature_store.ping()):
        pytest.skip("PostgreSQL или Redis недоступны")

    with psycopg.connect(postgres_url()) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT embedding::text FROM features.articles_ml WHERE embedding IS NOT NULL LIMIT 1;")
            row = cur.fetchone()
    sample_vec = parse_pgvector(row[0]) if row else np.ones(EMBEDDING_DIM, dtype=np.float32) / np.sqrt(EMBEDDING_DIM)

    svc.refresh_models()
    svc.embedder = _StubEmbedder(sample_vec)

    return TestClient(api_main.app)


def test_index_serves_vue_ui(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Habr Popularity ML Service" in resp.text
    assert "vue@3" in resp.text


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["postgres_ok"] is True
    assert body["redis_ok"] is True
    assert body["models_loaded"] is True
    assert set(body["model_versions"]) == set(TARGETS)


def test_hubs_and_metrics_endpoints(client: TestClient) -> None:
    resp = client.get("/hubs?limit=10")
    assert resp.status_code == 200
    hubs = resp.json()
    assert len(hubs) == 10
    assert {"alias", "title", "subscribers", "rating"} <= set(hubs[0].keys())

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert set(metrics_resp.json()["targets"]) == set(TARGETS)

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    assert {m["target"] for m in models_resp.json()} == set(TARGETS)


def test_predict_and_similar_endpoints(client: TestClient) -> None:
    payload = {
        "title": "Оптимизация запросов и индексы HNSW в PostgreSQL 16",
        "text_markdown": (
            "## Введение\nРазбираем работу с pgvector.\n```sql\nCREATE EXTENSION vector;\n```\n"
            + "Подробное техническое описание настройки и замеров. " * 15
        ),
        "hubs": ["postgresql", "sql", "python"],
        "tags": ["postgresql", "sql"],
        "pub_day": "Sat",
        "pub_hour": 11,
        "top_k_similar": 3,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_favorites"] >= 0.0
    assert isinstance(body["predicted_score"], float)
    assert body["predicted_views"] >= 0.0
    assert body["model_versions"] == api_main.service.model_versions
    assert body["computed_features"]["code_blocks_count"] == 1
    assert body["computed_features"]["headings_count"] == 1
    assert len(body["matched_hubs"]) >= 2
    assert len(body["similar_articles"]) == 3
    assert body["similar_articles"][0]["reading_count"] > 0

    sim_resp = client.post(
        "/similar",
        json={"title": payload["title"], "text_markdown": payload["text_markdown"], "top_k": 4},
    )
    assert sim_resp.status_code == 200
    assert len(sim_resp.json()) == 4


def test_predict_validation_error(client: TestClient) -> None:
    bad_payload = {
        "title": "Hi",
        "text_markdown": "Too short",
        "hubs": [],
        "pub_day": "BadDay",
        "pub_hour": 99,
    }
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422
