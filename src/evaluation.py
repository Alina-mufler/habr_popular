"""Оценка моделей: метрики регрессии, парный t-тест (гипотеза 3), проверка экспорта."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score

from src.config import ALPHA
from src.models import target_transform


def r2_transformed(target: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² в лог-шкале таргета: главная метрика (в исходной шкале R² определяют единичные хиты)."""
    func, _ = target_transform(target)
    return float(r2_score(func(y_true), func(y_pred)))


def evaluate_regression(target: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """R² в лог-шкале + ошибки в исходных единицах (штуки закладок, баллы рейтинга, просмотры)."""
    return {
        "r2_log": round(r2_transformed(target, y_true, y_pred), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "medae": round(float(median_absolute_error(y_true, y_pred)), 3),
    }


def paired_t_test(better: np.ndarray, worse: np.ndarray) -> dict[str, Any]:
    """Гипотеза 3: первая модель лучше (больше скор) — односторонний парный t-тест по фолдам CV.
    Фолды TimeSeriesSplit пересекаются по обучающим данным, поэтому p-value слегка занижен."""
    t_stat, p_two = stats.ttest_rel(better, worse)
    p_one = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
    delta = float(np.mean(better - worse))
    return {
        "delta_cv": round(delta, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": float(f"{p_one:.4e}"),
        "confirmed": bool(p_one < ALPHA and delta > 0),
    }


def verify_export(model_path: Path, X_sample: pd.DataFrame, expected: np.ndarray) -> None:
    """Загружает сохраненную модель и сверяет ее предсказания с исходной."""
    got = joblib.load(model_path).predict(X_sample)
    if not np.allclose(got, expected, rtol=1e-5, atol=1e-5):
        raise RuntimeError(f"Ошибка проверки экспорта {model_path}: предсказания не совпадают.")
