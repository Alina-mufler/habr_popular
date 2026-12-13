"""Текстовые эмбеддинги статей (Giga-Embeddings): текст для эмбеддинга, загрузка модели, кодирование."""

from __future__ import annotations

from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from src.config import EMBEDDING_MAX_CHARS, EMBEDDING_MODEL_ID


def build_article_text(
    title: str,
    hubs_info: list[dict[str, Any]] | None,
    text_markdown: str,
    tags: list[str] | None = None,
    max_chars: int = EMBEDDING_MAX_CHARS,
) -> str:
    """Заголовок, теги, хабы, начало статьи.
    Теги и хабы стоят до текста, чтобы не потеряться при обрезке по длине."""
    parts = [f"Заголовок: {title}"]
    tag_list = ", ".join(t.strip() for t in (tags or []) if t and t.strip())
    if tag_list:
        parts.append(f"Теги: {tag_list}")
    hub_titles = ", ".join(
        str(item["title"]) for item in (hubs_info or []) if isinstance(item, dict) and item.get("title")
    )
    if hub_titles:
        parts.append(f"Хабы: {hub_titles}")
    parts.append(f"Текст: {' '.join(text_markdown.split())[:max_chars]}")
    return "\n".join(parts)


def load_embedding_model(model_id: str = EMBEDDING_MODEL_ID) -> tuple[SentenceTransformer, str]:
    """На GPU в bfloat16, на CPU в float32 (bf16 на CPU медленный). Возвращает (модель, устройство)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    native_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    model_kwargs = {"dtype": torch.bfloat16 if native_bf16 else torch.float32}
    model = SentenceTransformer(model_id, device=device, trust_remote_code=True, model_kwargs=model_kwargs)
    return model, device


def encode(model: Any, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Нормированные эмбеддинги (косинусная близость = скалярное произведение)."""
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)
