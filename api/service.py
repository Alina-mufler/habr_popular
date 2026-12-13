"""Сервис онлайн-инференса: извлечение признаков, Redis Feature Store, Giga-Embeddings, модели и pgvector."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from api.schemas import HubItem, PredictRequest, PredictResponse, SimilarArticle, SimilarRequest
from src.config import ARTIFACTS_DIR, EMBEDDING_MODEL_ID, TARGETS
from src.db import connect, format_vector
from src.embeddings import build_article_text, encode, load_embedding_model
from src.features import CATEGORICAL_FEATURES, EMBEDDING_COLS, NUMERIC_FEATURES
from src.online_store import OnlineFeatureStore
from src.registry import MODELS_DIR, ModelRegistry
from src.text import extract_text_features


class PredictionService:
    """Хранит загруженные модели, эмбеддер и соединения с Redis/PostgreSQL."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR, models_dir: Path = MODELS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.feature_store = OnlineFeatureStore()
        self.registry = ModelRegistry(self.feature_store.client, root=models_dir)
        self.embedding_model_id = EMBEDDING_MODEL_ID
        # таргет -> (модель, info.json). Словарь подменяется целиком, поэтому запрос не увидит смесь версий
        self.loaded: dict[str, tuple[Any, dict[str, Any]]] = {}
        self.embedder: Any = None
        self.metadata: dict[str, Any] = {}
        self._reload_lock = threading.Lock()

    def startup(self) -> None:
        self.refresh_models()
        self.embedder, _ = load_embedding_model(self.embedding_model_id)

    @property
    def model_versions(self) -> dict[str, int]:
        return {target: info["version"] for target, (_, info) in self.loaded.items()}

    def models_ready(self) -> bool:
        return set(self.loaded) == set(TARGETS)

    def refresh_models(self) -> None:
        """Подгружает действующие версии из реестра, если они сменились (переобучение или откат)."""
        champions = self.registry.champions(list(TARGETS))
        if all(champions[t] == self.model_versions.get(t) for t in TARGETS):
            return
        with self._reload_lock:
            loaded = dict(self.loaded)
            for target, version in champions.items():
                current = loaded.get(target)
                if version is not None and (current is None or current[1]["version"] != version):
                    loaded[target] = self.registry.load(target, version)
                    print(f"Модель {target}: загружена версия v{version}", flush=True)
            self.loaded = loaded
            meta_path = self.artifacts_dir / "metadata.json"
            if meta_path.exists():
                self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    def check_postgres(self) -> bool:
        try:
            with connect(connect_timeout=3) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    return cur.fetchone() is not None
        except Exception:
            return False

    def encode_draft(
        self, title: str, hubs_info: list[dict[str, Any]], text_markdown: str, tags: list[str] | None = None
    ) -> np.ndarray:
        return encode(self.embedder, [build_article_text(title, hubs_info, text_markdown, tags=tags)])[0]

    def find_similar_by_vector(self, vector: np.ndarray, top_k: int) -> list[SimilarArticle]:
        vec_str = format_vector(vector)
        query = """
            SELECT
                id,
                title,
                ROUND((1 - (embedding <=> %s::vector))::numeric, 4) AS cosine_sim,
                favorites_count,
                score,
                reading_count
            FROM features.articles_ml
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (vec_str, vec_str, top_k))
                rows = cur.fetchall()

        return [
            SimilarArticle(
                id=int(r[0]),
                title=str(r[1]),
                cosine_sim=float(r[2]),
                favorites_count=int(r[3]),
                score=int(r[4]),
                reading_count=int(r[5]),
            )
            for r in rows
        ]

    def predict(self, req: PredictRequest) -> PredictResponse:
        started = time.perf_counter()

        text_feats = extract_text_features(req.text_markdown)
        matched_hubs, hub_feats = self.feature_store.compute_hub_features(req.hubs)

        computed = {
            "reading_time": text_feats["reading_time"],
            "headings_count": text_feats["headings_count"],
            "code_blocks_count": text_feats["code_blocks_count"],
            "hubs_count": len(req.hubs),
            "tags_count": len(req.tags),
            "is_corporative": int(req.is_corporative),
            **hub_feats,
            "pub_hour": req.pub_hour,
            "pub_day": req.pub_day,
        }

        embed_hubs = self.feature_store.hubs_for_embedding(req.hubs, matched_hubs)
        embedding = self.encode_draft(req.title, embed_hubs, req.text_markdown, tags=req.tags)
        row_data: dict[str, Any] = {col: computed[col] for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES}
        for col, val in zip(EMBEDDING_COLS, embedding.tolist()):
            row_data[col] = val
        X_frame = pd.DataFrame([row_data])

        loaded = self.loaded  # снимок на время запроса
        pred = {target: float(model.predict(X_frame)[0]) for target, (model, _) in loaded.items()}
        versions = {target: info["version"] for target, (_, info) in loaded.items()}
        similar = self.find_similar_by_vector(embedding, top_k=req.top_k_similar)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return PredictResponse(
            predicted_favorites=round(max(0.0, pred["favorites_count"]), 1),
            predicted_score=round(pred["score"], 1),
            predicted_views=round(max(0.0, pred["reading_count"])),
            model_versions=versions,
            computed_features=computed,
            matched_hubs=[HubItem(**h) for h in matched_hubs],
            similar_articles=similar,
            latency_ms=latency_ms,
        )

    def find_similar(self, req: SimilarRequest) -> list[SimilarArticle]:
        matched_hubs = self.feature_store.get_hubs(req.hubs) if req.hubs else []
        embed_hubs = self.feature_store.hubs_for_embedding(req.hubs, matched_hubs)
        embedding = self.encode_draft(req.title, embed_hubs, req.text_markdown)
        return self.find_similar_by_vector(embedding, top_k=req.top_k)
