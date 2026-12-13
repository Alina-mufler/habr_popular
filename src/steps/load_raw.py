"""uv run raw — загрузка parquet от сборщика (uv run collect) в raw.articles и пересборка витрины.

По умолчанию заменяет содержимое raw.articles и витрины features.articles_ml: в базе хранятся
только данные текущего сбора. С --append дописывает новые статьи и обновляет статистику известных.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import db
from src.config import RAW_PARQUET


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка RAW-слоя Habr из parquet в PostgreSQL")
    parser.add_argument("--path", type=Path, default=RAW_PARQUET, help="Parquet от сборщика (uv run collect)")
    parser.add_argument("--append", action="store_true", help="Не удалять старые данные, а дописать/обновить")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()

    if not args.path.exists():
        raise FileNotFoundError(f"Нет файла {args.path}. Сначала соберите данные: uv run collect")
    articles = pd.read_parquet(args.path).to_dict(orient="records")
    print(f"Прочитано {len(articles):,} статей из {args.path}")

    with db.connect() as conn:
        if not args.append:
            db.truncate_articles(conn)
            print("Старые данные удалены: raw.articles, features.articles_ml")
        for i in range(0, len(articles), args.batch_size):
            db.upsert_articles(conn, articles[i : i + args.batch_size])
            conn.commit()
            print(f"Загружено {min(i + args.batch_size, len(articles)):,} / {len(articles):,}")
        total, ts_min, ts_max = db.articles_summary(conn)
        refreshed = db.refresh_features(conn)
        conn.commit()

    print(f"В raw.articles: {total:,} статей. Витрина features.articles_ml обновлена: {refreshed:,} строк")
    if total:
        first, last = pd.to_datetime(ts_min, unit="s").date(), pd.to_datetime(ts_max, unit="s").date()
        print(f"Диапазон публикаций: {first} .. {last}")


if __name__ == "__main__":
    main()
