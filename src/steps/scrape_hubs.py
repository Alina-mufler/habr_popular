"""uv run scrape-hubs — каталог хабов Хабра (подписчики, рейтинг) в raw.hubs_scraped и обновление витрины."""

from __future__ import annotations

import argparse

from src import db
from src.config import HUBS_PARQUET
from src.hubs import scrape_hubs


def refresh_hubs(delay: float = 0.3) -> dict[str, int]:
    """Каталог хабов -> parquet и raw.hubs_scraped -> пересборка витрины (агрегаты хабов зависят от подписчиков)."""
    hubs = scrape_hubs(delay=delay)
    if hubs.empty:
        raise RuntimeError("Не удалось спарсить ни одного хаба.")
    HUBS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    hubs.to_parquet(HUBS_PARQUET, index=False)
    with db.connect() as conn:
        total = db.upsert_hubs(conn, hubs)
        refreshed = db.refresh_features(conn)
    return {"scraped": len(hubs), "hubs_total": total, "features_refreshed": refreshed}


def main() -> None:
    parser = argparse.ArgumentParser(description="Скрапинг каталога хабов Хабра в raw.hubs_scraped")
    parser.add_argument("--delay", type=float, default=0.3, help="Пауза между запросами, сек")
    args = parser.parse_args()

    stats = refresh_hubs(args.delay)
    print(f"Сохранено {stats['scraped']} хабов в {HUBS_PARQUET}")
    print(f"В raw.hubs_scraped: {stats['hubs_total']} хабов. Витрина features.articles_ml обновлена: {stats['features_refreshed']:,} строк")


if __name__ == "__main__":
    main()
