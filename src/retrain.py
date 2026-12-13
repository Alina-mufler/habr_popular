"""Еженедельное переобучение: действующая модель (champion) против претендента (challenger).

Сегодня T. Созревшими считаются статьи, опубликованные до M = T - 14 дней.
    проверочная неделя  [M - 7 дней, M)  — самые свежие созревшие статьи, их не видела ни одна модель;
    претендент          та же конфигурация, что у действующей модели (алгоритм и гиперпараметры —
                        sklearn.clone), обученная на всех статьях до проверочной недели.
Обе модели предсказывают проверочную неделю. Претендент заменяет действующую модель, если он не хуже:
не значимо хуже по одностороннему парному t-тесту (ttest_rel из курса) квадратов ошибок в лог-шкале
на одних и тех же статьях. При равенстве выигрывает претендент — он знает более свежие данные.
Полный перебор алгоритмов (uv run train) запускается вручную.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone

from src.config import ALPHA, HOLDOUT_DAYS, MATURE_DAYS, MIN_HOLDOUT_SIZE, RETRAIN_HISTORY
from src.evaluation import evaluate_regression
from src.features import FEATURE_COLS, period
from src.models import target_transform
from src.registry import ModelRegistry


def holdout_window(today: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[начало, конец) проверочной недели в UTC."""
    mature_until = pd.Timestamp(today, tz="UTC") - pd.Timedelta(days=MATURE_DAYS)
    return mature_until - pd.Timedelta(days=HOLDOUT_DAYS), mature_until


def compare_on_holdout(
    target: str, y_true: np.ndarray, champion_pred: np.ndarray, challenger_pred: np.ndarray
) -> dict[str, Any]:
    """Метрики обеих моделей и проверка «претендент значимо хуже» (H1: его ошибки больше)."""
    func, _ = target_transform(target)
    champion_err = (func(y_true) - func(champion_pred)) ** 2
    challenger_err = (func(y_true) - func(challenger_pred)) ** 2
    if np.allclose(champion_err, challenger_err):
        t_stat, p_worse = 0.0, 1.0
    else:
        t_stat, p_two = stats.ttest_rel(challenger_err, champion_err)
        p_worse = float(p_two / 2 if t_stat > 0 else 1 - p_two / 2)
    return {
        "champion": evaluate_regression(target, y_true, champion_pred),
        "challenger": evaluate_regression(target, y_true, challenger_pred),
        "t_stat": round(float(t_stat), 4),
        "p_worse": float(f"{p_worse:.4e}"),
        "promote": bool(p_worse >= ALPHA),
    }


def retrain_target(target: str, df: pd.DataFrame, registry: ModelRegistry, today: date) -> dict[str, Any]:
    """Одно переобучение для таргета. Возвращает запись для истории (что сравнивали и что решили)."""
    holdout_from, holdout_to = holdout_window(today)
    train = df[df["published_at"] < holdout_from]
    holdout = df[(df["published_at"] >= holdout_from) & (df["published_at"] < holdout_to)]
    record: dict[str, Any] = {
        "target": target,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "today": today.isoformat(),
        "holdout": [f"{holdout_from:%Y-%m-%d}", f"{holdout_to - timedelta(days=1):%Y-%m-%d}"],
        "holdout_size": len(holdout),
        "train_size": len(train),
    }

    champion_version = registry.champions([target])[target]
    if champion_version is None:
        return {**record, "decision": "skip", "reason": "нет действующей модели: сначала uv run train"}
    champion, info = registry.load(target, champion_version)
    record["champion_version"] = champion_version
    if len(holdout) < MIN_HOLDOUT_SIZE:
        return {**record, "decision": "skip", "reason": f"в проверочной неделе меньше {MIN_HOLDOUT_SIZE} статей"}
    if info["train_period"][1] >= period(train)[1]:
        return {**record, "decision": "skip", "reason": "действующая модель уже обучена на этих данных"}

    challenger = clone(champion).fit(train[FEATURE_COLS], train[target].to_numpy(dtype=np.float64))
    y_true = holdout[target].to_numpy(dtype=np.float64)
    comparison = compare_on_holdout(
        target, y_true, champion.predict(holdout[FEATURE_COLS]), challenger.predict(holdout[FEATURE_COLS])
    )
    record.update(comparison)
    if not comparison["promote"]:
        return {**record, "decision": "keep", "reason": "претендент значимо хуже на проверочной неделе"}

    version = registry.save(target, challenger, {
        "source": "retrain",
        "model": info["model"],
        "feature_set": info["feature_set"],
        "best_params": info.get("best_params"),
        "train_period": period(train),
        "eval_period": record["holdout"],
        "eval_metrics": comparison["challenger"],
        "previous_version": champion_version,
    })
    registry.set_champion(target, version)
    return {**record, "decision": "promote", "new_version": version}


def append_history(records: list[dict[str, Any]], path: Path = RETRAIN_HISTORY) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
