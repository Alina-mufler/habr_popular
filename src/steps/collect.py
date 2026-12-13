"""uv run collect — сбор статей Хабра по диапазону ID в data/raw/habr_raw.parquet.

Пример: uv run collect --min-id 1077147 --max-id 1112828 (статьи от 1 сентября до 22 ноября 2026).
ID статьи видно в ее адресе: habr.com/ru/articles/<id>/. В итоговый parquet попадают только статьи,
опубликованные в окне дат (--date-from / --date-to): черновики, созданные раньше, публикуются позже.

Каждый чанк ID сохраняется в data/raw/collect_parts/, поэтому прерванный сбор продолжается с места
остановки. В конце чанки склеиваются в один parquet со схемой raw.articles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.config import DATE_FROM, DATE_TO, PARTS_DIR, RAW_PARQUET
from src.habr_api import ARTICLE_COLUMNS, HabrClient, chunk_starts, iter_article_chunks, window_bounds


def merge_parts(parts_dir: Path, date_from: str, date_to: str, out_path: Path) -> pd.DataFrame:
    """Склеивает чанки, оставляет русскоязычные статьи из окна дат."""
    frames = [f for f in (pd.read_parquet(p) for p in sorted(parts_dir.glob("part_*.parquet"))) if not f.empty]
    if not frames:
        raise RuntimeError(f"В {parts_dir} нет собранных статей.")
    df = pd.concat(frames, ignore_index=True)
    ts_from, ts_to = window_bounds(date_from, date_to)
    df = df[(df["language"] == "ru") & (df["time_published"] >= ts_from) & (df["time_published"] < ts_to)]
    df = df.drop_duplicates("id").sort_values("time_published").reset_index(drop=True)[ARTICLE_COLUMNS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Сбор статей Хабра через API в parquet (raw-слой)")
    parser.add_argument("--min-id", type=int, help="Первый ID статьи (из адреса habr.com/ru/articles/<id>/)")
    parser.add_argument("--max-id", type=int, help="Последний ID статьи включительно")
    parser.add_argument("--date-from", default=DATE_FROM, help="Оставить статьи, опубликованные с этой даты (UTC)")
    parser.add_argument("--date-to", default=DATE_TO, help="...и по эту дату включительно")
    parser.add_argument("--workers", type=int, default=5, help="Параллельных запросов")
    parser.add_argument("--delay", type=float, default=0.15, help="Пауза после запроса в каждом потоке, с")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--parts-dir", type=Path, default=PARTS_DIR, help="Куда сохранять чанки (для продолжения)")
    parser.add_argument("--out", type=Path, default=RAW_PARQUET)
    parser.add_argument("--merge-only", action="store_true", help="Только склеить уже собранные чанки")
    args = parser.parse_args()
    if not args.merge_only and (args.min_id is None or args.max_id is None):
        parser.error("укажите --min-id и --max-id (или --merge-only)")

    args.parts_dir.mkdir(parents=True, exist_ok=True)
    if not args.merge_only:
        starts = chunk_starts(args.min_id, args.max_id, args.chunk_size)
        pending = [s for s in starts if not (args.parts_dir / f"part_{s:07d}.parquet").exists()]
        print(f"ID {args.min_id:,}..{args.max_id:,}: чанков {len(starts)}, осталось {len(pending)}")
        with HabrClient(workers=args.workers, delay=args.delay) as client:
            total = 0
            progress = tqdm(total=len(pending), desc="Чанки", unit="chunk")
            for start, rows, statuses in iter_article_chunks(client, pending, args.chunk_size):
                pd.DataFrame(rows, columns=ARTICLE_COLUMNS).to_parquet(
                    args.parts_dir / f"part_{start:07d}.parquet", index=False
                )
                total += len(rows)
                progress.update(1)
                progress.set_postfix(articles=total, last=len(rows), failed=statuses.get(0, 0))
            progress.close()

    df = merge_parts(args.parts_dir, args.date_from, args.date_to, args.out)
    first = pd.to_datetime(df["time_published"].min(), unit="s").date()
    last = pd.to_datetime(df["time_published"].max(), unit="s").date()
    print(f"Сохранено {len(df):,} статей ({first} .. {last}) -> {args.out}")


if __name__ == "__main__":
    main()
