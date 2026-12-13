"""FastAPI REST API и отдача веб-интерфейса Vue.js."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import uvicorn

from api.schemas import (
    HealthResponse,
    HubItem,
    ModelVersion,
    PredictRequest,
    PredictResponse,
    SimilarArticle,
    SimilarRequest,
)
from api.service import PredictionService

STATIC_DIR = Path(__file__).parent / "static"
service = PredictionService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.startup()
    yield


app = FastAPI(
    title="Habr Popularity ML Service",
    description=(
        "Прогноз закладок, рейтинга и просмотров статьи на Хабре + подбор похожих публикаций через pgvector. "
        "Новые версии моделей из реестра подхватываются без перезапуска."
    ),
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pg_ok = service.check_postgres()
    redis_ok = service.feature_store.ping()
    service.refresh_models()
    models_ok = service.models_ready() and service.embedder is not None
    status = "ok" if (pg_ok and redis_ok and models_ok) else "degraded"
    return HealthResponse(
        status=status,
        postgres_ok=pg_ok,
        redis_ok=redis_ok,
        models_loaded=models_ok,
        model_versions=service.model_versions,
        embedding_model=service.embedding_model_id,
    )


@app.get("/hubs", response_model=list[HubItem])
def list_hubs(limit: int = 500) -> list[HubItem]:
    if not service.feature_store.ping():
        raise HTTPException(status_code=503, detail="Redis недоступен")
    return [HubItem(**h) for h in service.feature_store.list_all_hubs(limit=limit)]


@app.get("/metrics")
def model_metrics() -> dict[str, Any]:
    """Отчет последнего полного эксперимента (uv run train): все алгоритмы, гипотеза 3."""
    return service.metadata


@app.get("/models", response_model=list[ModelVersion])
def models() -> list[ModelVersion]:
    """Действующие версии моделей: алгоритм, период обучения и метрики на отложенном периоде."""
    service.refresh_models()
    return [ModelVersion(**info) for _, (_, info) in service.loaded.items()]


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    service.refresh_models()
    if not service.models_ready() or service.embedder is None:
        raise HTTPException(status_code=503, detail="Модели еще не загружены")
    return service.predict(req)


@app.post("/similar", response_model=list[SimilarArticle])
def similar(req: SimilarRequest) -> list[SimilarArticle]:
    if service.embedder is None:
        raise HTTPException(status_code=503, detail="Модель эмбеддингов не загружена")
    return service.find_similar(req)


def run() -> None:
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    run()
