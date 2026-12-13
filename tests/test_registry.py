"""Реестр моделей и подхват новой версии API без перезапуска (Redis подменен словарем)."""

from __future__ import annotations

import pytest
import redis

from api.service import PredictionService
from src.config import TARGETS
from src.registry import CHAMPION_KEY, ModelRegistry


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.down = False

    def set(self, key: str, value: object) -> None:
        self.data[key] = str(value)

    def mget(self, keys: list[str]) -> list[str | None]:
        if self.down:
            raise redis.ConnectionError("redis down")
        return [self.data.get(k) for k in keys]


def test_registry_versions_champion_and_fallback(tmp_path) -> None:
    client = FakeRedis()
    reg = ModelRegistry(client, root=tmp_path)  # type: ignore[arg-type]
    assert reg.champions(["score"]) == {"score": None}

    v1 = reg.save("score", {"weights": 1}, {"model": "Ridge"})
    v2 = reg.save("score", {"weights": 2}, {"model": "LightGBM"})
    assert (v1, v2) == (1, 2) and reg.versions("score") == [1, 2]

    # без ключа в Redis действующая — последняя версия; откат — ключом на старую
    assert reg.champions(["score"]) == {"score": 2}
    reg.set_champion("score", 1)
    assert client.data[CHAMPION_KEY.format(target="score")] == "1"
    model, info = reg.load("score", 1)
    assert model == {"weights": 1} and info["version"] == 1 and info["model"] == "Ridge"

    client.down = True  # Redis недоступен -> последняя версия на диске
    assert reg.champions(["score"]) == {"score": 2}
    with pytest.raises(ValueError):
        reg.set_champion("score", 99)


def test_service_picks_up_new_champion(tmp_path) -> None:
    client = FakeRedis()
    reg = ModelRegistry(client, root=tmp_path)  # type: ignore[arg-type]
    for target in TARGETS:
        reg.set_champion(target, reg.save(target, {"target": target, "gen": 1}, {"model": "Ridge"}))

    svc = PredictionService(artifacts_dir=tmp_path)
    svc.registry = reg
    svc.refresh_models()
    assert svc.models_ready() and svc.model_versions == {t: 1 for t in TARGETS}

    first = svc.loaded
    svc.refresh_models()  # версии не менялись -> ничего не перезагружается
    assert svc.loaded is first

    # переобучение выкатило v2 только для score: API подхватывает ее, остальные модели не трогает
    reg.set_champion("score", reg.save("score", {"target": "score", "gen": 2}, {"model": "LightGBM"}))
    svc.refresh_models()
    assert svc.model_versions == {**{t: 1 for t in TARGETS}, "score": 2}
    assert svc.loaded["score"][0]["gen"] == 2
    assert svc.loaded["favorites_count"] is first["favorites_count"]
