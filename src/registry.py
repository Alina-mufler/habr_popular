"""Реестр моделей: версии на диске, указатель на действующую версию (champion) — в Redis.

    artifacts/models/{таргет}/v{N}/model.joblib   — обученная модель
    artifacts/models/{таргет}/v{N}/info.json      — алгоритм, период обучения, метрики
    Redis: habr:model:{таргет}:champion = N       — какую версию отдает API

Версия создается только для модели, которая идет в работу (ручной `uv run train` или претендент,
победивший при переобучении), поэтому без ключа в Redis действующей считается последняя версия.
Откат: SET habr:model:{таргет}:champion <старая версия> — API подхватит его на следующем запросе.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

import joblib
import redis

from src.config import ARTIFACTS_DIR

MODELS_DIR = ARTIFACTS_DIR / "models"
CHAMPION_KEY = "habr:model:{target}:champion"


class ModelRegistry:
    def __init__(self, client: redis.Redis, root: Path = MODELS_DIR) -> None:
        self.client = client
        self.root = root

    def versions(self, target: str) -> list[int]:
        target_dir = self.root / target
        if not target_dir.exists():
            return []
        found = (p.name[1:] for p in target_dir.iterdir() if (p / "model.joblib").exists())
        return sorted(int(v) for v in found if v.isdigit())

    def save(self, target: str, model: Any, info: dict[str, Any]) -> int:
        """Сохраняет модель новой версией и возвращает ее номер (указатель champion не трогает)."""
        version = max(self.versions(target), default=0) + 1
        final_dir = self.root / target / f"v{version}"
        tmp_dir = final_dir.with_name(f".tmp_v{version}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        joblib.dump(model, tmp_dir / "model.joblib")
        record = {"target": target, "version": version, "created_at": datetime.now(timezone.utc).isoformat(), **info}
        (tmp_dir / "info.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), "utf-8")
        tmp_dir.rename(final_dir)  # API не увидит недописанную версию
        return version

    def set_champion(self, target: str, version: int) -> None:
        if version not in self.versions(target):
            raise ValueError(f"Нет версии v{version} модели {target}")
        self.client.set(CHAMPION_KEY.format(target=target), version)

    def champions(self, targets: list[str]) -> dict[str, int | None]:
        """Действующие версии: из Redis, а если ключа нет или Redis недоступен — последняя на диске."""
        try:
            stored = self.client.mget([CHAMPION_KEY.format(target=t) for t in targets])
        except redis.RedisError:
            stored = [None] * len(targets)
        result: dict[str, int | None] = {}
        for target, value in zip(targets, stored):
            on_disk = self.versions(target)
            if value is not None and int(value) in on_disk:
                result[target] = int(value)
            else:
                result[target] = on_disk[-1] if on_disk else None
        return result

    def load(self, target: str, version: int) -> tuple[Any, dict[str, Any]]:
        version_dir = self.root / target / f"v{version}"
        info = json.loads((version_dir / "info.json").read_text(encoding="utf-8"))
        return joblib.load(version_dir / "model.joblib"), info
