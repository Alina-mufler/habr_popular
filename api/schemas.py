"""Pydantic-схемы запросов и ответов REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DayOfWeek = Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


class PredictRequest(BaseModel):
    title: str = Field(..., min_length=5, max_length=250, description="Заголовок статьи")
    text_markdown: str = Field(..., min_length=50, description="Текст черновика в формате Markdown")
    hubs: list[str] = Field(..., min_length=1, max_length=10, description="Список alias хабов Хабра")
    tags: list[str] = Field(default_factory=list, max_length=20, description="Список тегов статьи")
    is_corporative: bool = Field(default=False, description="Публикация в блоге компании")
    pub_day: DayOfWeek = Field(default="Wed", description="Планируемый день недели (Mon..Sun)")
    pub_hour: int = Field(default=12, ge=0, le=23, description="Планируемый час публикации (МСК, 0..23)")
    top_k_similar: int = Field(default=5, ge=1, le=10, description="Сколько похожих статей вернуть из pgvector")


class SimilarRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=250, description="Заголовок статьи")
    text_markdown: str = Field(..., min_length=20, description="Текст статьи")
    hubs: list[str] = Field(default_factory=list, max_length=10, description="Опциональные хабы")
    top_k: int = Field(default=5, ge=1, le=10, description="Количество похожих статей")


class HubItem(BaseModel):
    alias: str
    title: str
    subscribers: int
    rating: float


class SimilarArticle(BaseModel):
    id: int
    title: str
    cosine_sim: float
    favorites_count: int
    score: int
    reading_count: int


class PredictResponse(BaseModel):
    predicted_favorites: float
    predicted_score: float
    predicted_views: float
    model_versions: dict[str, int]
    computed_features: dict[str, Any]
    matched_hubs: list[HubItem]
    similar_articles: list[SimilarArticle]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    postgres_ok: bool
    redis_ok: bool
    models_loaded: bool
    model_versions: dict[str, int]
    embedding_model: str


class ModelVersion(BaseModel):
    target: str
    version: int
    created_at: str
    source: str
    model: str
    feature_set: str
    train_period: list[str]
    eval_period: list[str]
    eval_metrics: dict[str, float]
