"""uv run retrain — еженедельное переобучение champion / challenger для всех таргетов (см. src/retrain.py).

То же самое раз в неделю запускает Celery beat. Итоги дописываются в artifacts/retrain_history.jsonl.
  uv run retrain                     как сегодня
  uv run retrain --today 2026-12-07  как будто сегодня 7 декабря (проверочная неделя 16-22 ноября)
"""

from __future__ import annotations

import argparse
from datetime import date
from typing import Any

from src.config import TARGETS
from src.features import load_ml_dataset
from src.online_store import get_redis_client
from src.registry import ModelRegistry
from src.retrain import append_history, retrain_target


def retrain_all(today: date | None = None) -> list[dict[str, Any]]:
    today = today or date.today()
    df = load_ml_dataset()
    registry = ModelRegistry(get_redis_client())
    records = []
    for target in TARGETS:
        record = retrain_target(target, df, registry, today)
        records.append(record)
        line = f"{target}: {record['decision']}, проверочная неделя {record['holdout']} ({record['holdout_size']} статей)"
        if "champion" in record:
            line += (f" | R2(log) v{record['champion_version']}={record['champion']['r2_log']}"
                     f" -> претендент {record['challenger']['r2_log']}, p(хуже)={record['p_worse']}")
        if "reason" in record:
            line += f" | {record['reason']}"
        print(line, flush=True)
    append_history(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Еженедельное переобучение моделей (champion / challenger)")
    parser.add_argument("--today", type=date.fromisoformat, help="Дата запуска, YYYY-MM-DD (по умолчанию сегодня)")
    args = parser.parse_args()
    retrain_all(args.today)


if __name__ == "__main__":
    main()
