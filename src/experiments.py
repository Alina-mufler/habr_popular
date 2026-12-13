"""Эксперимент для одного таргета: 4 алгоритма x 2 набора признаков с подбором гиперпараметров.

Подбор гиперпараметров — кросс-валидация TimeSeriesSplit внутри train (обучение всегда на прошлом,
проверка на будущем) по R² в лог-шкале. Лучшая модель выбирается по CV, test — только для отчета.
Гипотеза 3: эмбеддинги улучшают модель по сравнению с одними табличными признаками.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit, cross_val_score

from src.config import CV_FOLDS, N_ITER, RANDOM_STATE
from src.evaluation import evaluate_regression, paired_t_test, r2_transformed
from src.models import build_model, model_specs

FEATURE_SETS = (("tabular", False), ("tabular_plus_embeddings", True))


def run_experiments(
    target: str, X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: np.ndarray, y_test: np.ndarray
) -> tuple[Any, dict[str, Any]]:
    """Возвращает лучшую по CV модель и сводку: все эксперименты, гипотеза 3, лучшая модель."""
    cv = TimeSeriesSplit(n_splits=CV_FOLDS)
    scorer = make_scorer(partial(r2_transformed, target))
    experiments: list[dict[str, Any]] = []
    best_by_set: dict[str, dict[str, Any]] = {}
    best: tuple[dict[str, Any], Any] | None = None

    for feature_set, use_emb in FEATURE_SETS:
        print(f"\n--- {target}, признаки: {feature_set} ---")
        for name, estimator, grid, use_grid in model_specs():
            model = build_model(estimator, use_emb, target)
            if use_grid:
                search = GridSearchCV(model, param_grid=grid, cv=cv, scoring=scorer, n_jobs=1)
            else:
                search = RandomizedSearchCV(
                    model, grid, n_iter=N_ITER, cv=cv, scoring=scorer, random_state=RANDOM_STATE, n_jobs=1
                )
            search.fit(X_train, y_train)
            folds = cross_val_score(search.best_estimator_, X_train, y_train, cv=cv, scoring=scorer)

            record = {
                "feature_set": feature_set,
                "model": name,
                "cv_r2_log_mean": round(float(folds.mean()), 4),
                "cv_r2_log_std": round(float(folds.std()), 4),
                "cv_fold_scores": [round(float(s), 4) for s in folds],
                "test_metrics": evaluate_regression(target, y_test, search.best_estimator_.predict(X_test)),
                "best_params": {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()},
            }
            experiments.append(record)
            print(
                f"  {name:<13} CV R2(log)={record['cv_r2_log_mean']:.4f} (+/- {record['cv_r2_log_std']:.4f}) "
                f"| test {record['test_metrics']} | {record['best_params']}",
                flush=True,
            )
            if feature_set not in best_by_set or record["cv_r2_log_mean"] > best_by_set[feature_set]["cv_r2_log_mean"]:
                best_by_set[feature_set] = record
            if best is None or record["cv_r2_log_mean"] > best[0]["cv_r2_log_mean"]:
                best = (record, search.best_estimator_)

    tab, emb = best_by_set["tabular"], best_by_set["tabular_plus_embeddings"]
    hypothesis_3 = {
        "best_tabular_model": tab["model"],
        "best_tabular_cv_r2_log": tab["cv_r2_log_mean"],
        "best_emb_model": emb["model"],
        "best_emb_cv_r2_log": emb["cv_r2_log_mean"],
        **paired_t_test(np.array(emb["cv_fold_scores"]), np.array(tab["cv_fold_scores"])),
    }
    verdict = "ПОДТВЕРЖДЕНА" if hypothesis_3["confirmed"] else "НЕ ПОДТВЕРЖДЕНА"
    print(
        f"\nГипотеза 3 ({target}): tabular={tab['cv_r2_log_mean']:.4f} ({tab['model']}) -> "
        f"+эмбеддинги={emb['cv_r2_log_mean']:.4f} ({emb['model']}), p={hypothesis_3['p_value']:.4e} -> {verdict}"
    )
    assert best is not None
    return best[1], {"experiments": experiments, "hypothesis_3": hypothesis_3, "best_model": best[0]}
