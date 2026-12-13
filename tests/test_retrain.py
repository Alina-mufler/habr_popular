"""Еженедельное переобучение champion / challenger на синтетических данных (без БД и Redis)."""

from __future__ import annotations

from datetime import date
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.models import build_model
from src.registry import ModelRegistry
from src.retrain import append_history, compare_on_holdout, holdout_window, retrain_target
from test_registry import FakeRedis
from test_unit import make_feature_frame


def test_holdout_window_is_last_mature_week() -> None:
    start, end = holdout_window(date(2026, 12, 7))
    assert (str(start.date()), str(end.date())) == ("2026-11-16", "2026-11-23")  # [16, 23): 16-22 ноября


def test_compare_on_holdout_promotes_unless_significantly_worse() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 100, size=300).astype(float)
    good = y * rng.uniform(0.9, 1.1, size=300)
    bad = y * rng.uniform(0.2, 3.0, size=300)
    assert compare_on_holdout("favorites_count", y, good, bad)["promote"] is False  # претендент хуже
    assert compare_on_holdout("favorites_count", y, bad, good)["promote"] is True  # претендент лучше
    assert compare_on_holdout("favorites_count", y, good, good)["promote"] is True  # равны -> свежий


def _dataset(n: int = 1500) -> pd.DataFrame:
    """Статьи с 1 сентября по ~30 ноября 2026, закладки зависят от времени чтения."""
    df = make_feature_frame(n, seed=1)
    df["published_at"] = pd.date_range("2026-09-01", "2026-11-30", periods=n, tz="UTC")
    df["favorites_count"] = np.round(np.expm1(0.2 * df["reading_time"]) + np.random.default_rng(1).poisson(2, n))
    return df


def test_retrain_target_promotes_fresher_model_and_skips_repeat(tmp_path) -> None:
    df = _dataset()
    registry = ModelRegistry(FakeRedis(), root=tmp_path)  # type: ignore[arg-type]
    old_train = df[df["published_at"] < "2026-10-01"]
    champion = build_model(Ridge(alpha=1.0), use_embeddings=False, target="favorites_count")
    champion.fit(old_train, old_train["favorites_count"])
    registry.set_champion("favorites_count", registry.save("favorites_count", champion, {
        "model": "Ridge", "feature_set": "tabular", "train_period": ["2026-09-01", "2026-09-30"],
    }))

    record = retrain_target("favorites_count", df, registry, date(2026, 12, 7))
    assert record["holdout"] == ["2026-11-16", "2026-11-22"] and record["holdout_size"] > 0
    assert record["decision"] == "promote" and record["new_version"] == 2
    assert registry.champions(["favorites_count"]) == {"favorites_count": 2}
    _, info = registry.load("favorites_count", 2)
    assert info["source"] == "retrain" and info["train_period"][1] == "2026-11-15" and info["previous_version"] == 1

    # второй запуск в ту же неделю: новая модель уже обучена на этих данных
    again = retrain_target("favorites_count", df, registry, date(2026, 12, 7))
    assert again["decision"] == "skip" and "уже обучена" in again["reason"]

    path = tmp_path / "history.jsonl"
    append_history([record, again], path)
    assert [json.loads(line)["decision"] for line in path.read_text(encoding="utf-8").splitlines()] == ["promote", "skip"]
