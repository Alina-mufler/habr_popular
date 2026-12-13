"""Модели регрессии: преобразование таргета, пайплайн и спецификации 4 алгоритмов.

Одна схема для всех трех таргетов (закладки, рейтинг, просмотры): у всех тяжелый правый хвост,
поэтому модель учится на логарифме таргета, а предсказание возвращается в исходных единицах.
"""

from __future__ import annotations

from typing import Any, Callable

from lightgbm import LGBMRegressor
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import RANDOM_STATE
from src.features import build_preprocessor


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """log1p с сохранением знака: рейтинг бывает отрицательным."""
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


def signed_expm1(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.sign(arr) * np.expm1(np.abs(arr))


def target_transform(target: str) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    """(прямое, обратное) преобразование таргета. Закладки и просмотры >= 0, рейтинг — любого знака."""
    if target == "score":
        return signed_log1p, signed_expm1
    return np.log1p, np.expm1


def build_model(estimator: Any, use_embeddings: bool, target: str) -> TransformedTargetRegressor:
    """Препроцессинг признаков + алгоритм, обучение на преобразованном таргете."""
    func, inverse = target_transform(target)
    pipe = Pipeline(steps=[("prep", build_preprocessor(use_embeddings=use_embeddings)), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=func, inverse_func=inverse, check_inverse=False)


def model_specs() -> list[tuple[str, Any, dict[str, list[Any]], bool]]:
    """(имя, алгоритм, сетка гиперпараметров, GridSearch вместо RandomizedSearch).
    Базовый алгоритм — Ridge (линейная регрессия), дополнительные — RandomForest, LightGBM, XGBoost."""
    p = "regressor__model__"
    return [
        (
            "Ridge",
            Ridge(random_state=RANDOM_STATE),
            {f"{p}alpha": [0.1, 1.0, 10.0, 50.0, 200.0]},
            True,
        ),
        (
            "RandomForest",
            RandomForestRegressor(random_state=RANDOM_STATE, max_features="sqrt", n_jobs=-1),
            {
                f"{p}n_estimators": [200, 400],
                f"{p}max_depth": [10, 16, None],
                f"{p}min_samples_leaf": [2, 5, 10],
            },
            False,
        ),
        (
            "LightGBM",
            LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1),
            {
                f"{p}n_estimators": [200, 400, 600],
                f"{p}learning_rate": [0.03, 0.05, 0.1],
                f"{p}num_leaves": [15, 31, 63],
                f"{p}min_child_samples": [20, 40, 60],
                f"{p}subsample": [0.8, 1.0],
                f"{p}subsample_freq": [1],
            },
            False,
        ),
        (
            "XGBoost",
            XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, tree_method="hist", objective="reg:squarederror"),
            {
                f"{p}n_estimators": [200, 400, 600],
                f"{p}learning_rate": [0.03, 0.05, 0.1],
                f"{p}max_depth": [3, 4, 6],
                f"{p}subsample": [0.8, 1.0],
                f"{p}colsample_bytree": [0.7, 0.9],
            },
            False,
        ),
    ]
