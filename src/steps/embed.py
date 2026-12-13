"""uv run embed — эмбеддинги статей витрины в features.articles_ml (pgvector) и HNSW-индекс."""

from __future__ import annotations

import argparse

from tqdm import tqdm

from src import db
from src.config import EMBEDDING_MODEL_ID
from src.embeddings import build_article_text, encode, load_embedding_model


def embed_articles(
    model_id: str = EMBEDDING_MODEL_ID, batch_size: int = 32, chunk_size: int = 256, force: bool = False
) -> dict[str, int]:
    """Эмбеддинги статей витрины без эмбеддинга (или всех при force) + HNSW-индекс."""
    with db.connect() as conn:
        articles = db.fetch_articles_for_embedding(conn, force=force)
        if not articles:
            total, filled = db.ensure_embedding_index(conn)
            conn.commit()
            return {"embedded": 0, "filled": filled, "total": total}

        model, device = load_embedding_model(model_id)
        print(f"Статей к обработке: {len(articles):,}. Модель {model_id} на {device}", flush=True)
        for start in tqdm(range(0, len(articles), chunk_size), desc="Эмбеддинги"):
            chunk = articles[start : start + chunk_size]
            texts = [build_article_text(a["title"], a["hubs_info"], a["text_markdown"], tags=a["tags"]) for a in chunk]
            db.save_embeddings(conn, [a["id"] for a in chunk], encode(model, texts, batch_size=batch_size))
            conn.commit()

        total, filled = db.ensure_embedding_index(conn)
        conn.commit()
    return {"embedded": len(articles), "filled": filled, "total": total}


def main() -> None:
    parser = argparse.ArgumentParser(description="Расчет эмбеддингов статей в features.articles_ml")
    parser.add_argument("--model", default=EMBEDDING_MODEL_ID, help="Идентификатор модели на Hugging Face")
    parser.add_argument("--batch-size", type=int, default=32, help="Размер батча для инференса")
    parser.add_argument("--chunk-size", type=int, default=256, help="Сколько статей записывать в БД за раз")
    parser.add_argument("--force", action="store_true", help="Пересчитать эмбеддинги для всех статей")
    args = parser.parse_args()

    stats = embed_articles(args.model, args.batch_size, args.chunk_size, args.force)
    print(f"Готово. Посчитано {stats['embedded']:,}. Эмбеддинги: {stats['filled']:,} / {stats['total']:,} (HNSW-индекс создан).")


if __name__ == "__main__":
    main()
