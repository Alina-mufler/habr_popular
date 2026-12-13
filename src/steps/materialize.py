"""uv run materialize — материализация хабов и признаков статей из PostgreSQL в Redis (online store)."""

from __future__ import annotations

import argparse

from src.online_store import OnlineFeatureStore


def materialize(articles_limit: int = 1000) -> dict[str, int]:
    store = OnlineFeatureStore()
    if not store.ping():
        raise RuntimeError("Не удалось подключиться к Redis. Проверьте docker compose up -d redis.")
    return store.materialize_from_postgres(articles_limit=articles_limit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Материализация признаков из PostgreSQL в Redis")
    parser.add_argument("--articles-limit", type=int, default=1000, help="Сколько последних статей кэшировать")
    args = parser.parse_args()

    stats = materialize(args.articles_limit)
    print(f"Материализация в Redis: хабов={stats['hubs_materialized']}, названий хабов={stats['hub_titles']}, "
          f"статей={stats['articles_materialized']}")


if __name__ == "__main__":
    main()
