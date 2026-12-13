"""uv run train — полный эксперимент для трех таргетов: закладки, рейтинг, просмотры.

Для каждого таргета: 4 алгоритма x 2 набора признаков, подбор гиперпараметров, лучшая модель.
Train / test делятся по дате публикации. Лучшая модель каждого таргета сохраняется в реестр
(artifacts/models/) новой версией и становится действующей — API подхватит ее сам.
Для отчетов (notebooks/) — artifacts/metadata.json (эксперименты, гипотеза 3) и test_predictions.parquet.
"""

from __future__ import annotations

import argparse
import json
from typing import Any
import warnings

import numpy as np

from src import config
from src.evaluation import verify_export
from src.experiments import run_experiments
from src.features import CATEGORICAL_FEATURES, FEATURE_COLS, NUMERIC_FEATURES, load_ml_dataset, period, time_split
from src.online_store import get_redis_client
from src.registry import ModelRegistry

warnings.filterwarnings("ignore", category=UserWarning)

def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение моделей закладок, рейтинга и просмотров")
    parser.add_argument("--test-from", default=config.TEST_FROM, help="Статьи с этой даты (UTC) идут в test")
    parser.add_argument("--targets", nargs="+", default=list(config.TARGETS), choices=list(config.TARGETS))
    args = parser.parse_args()

    df = load_ml_dataset()
    train_df, test_df = time_split(df, args.test_from)
    print(f"Статей: {len(df):,}. Train {len(train_df):,} {period(train_df)}, test {len(test_df):,} {period(test_df)}")
    X_train, X_test = train_df[FEATURE_COLS], test_df[FEATURE_COLS]

    out = config.ARTIFACTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    predictions = test_df[["id", "title", "published_at"]].reset_index(drop=True)
    summaries: dict[str, Any] = {}
    registry = ModelRegistry(get_redis_client())

    for target in args.targets:
        print(f"\n================ {target} ({config.TARGETS[target]}) ================")
        y_train = train_df[target].to_numpy(dtype=np.float64)
        y_test = test_df[target].to_numpy(dtype=np.float64)
        model, summary = run_experiments(target, X_train, X_test, y_train, y_test)

        best = summary["best_model"]
        version = registry.save(target, model, {
            "source": "train",
            "model": best["model"],
            "feature_set": best["feature_set"],
            "best_params": best["best_params"],
            "train_period": period(train_df),
            "eval_period": period(test_df),
            "cv_r2_log": best["cv_r2_log_mean"],
            "eval_metrics": best["test_metrics"],
        })
        test_pred = model.predict(X_test)
        verify_export(registry.root / target / f"v{version}" / "model.joblib", X_test.iloc[:5], test_pred[:5])
        registry.set_champion(target, version)

        predictions[target] = y_test
        predictions[f"{target}_pred"] = test_pred
        summaries[target] = {**summary, "version": version}
        print(f"Лучшая модель: {best['model']} ({best['feature_set']}), test {best['test_metrics']}. Версия v{version} — действующая")

    predictions.to_parquet(out / "test_predictions.parquet", index=False)
    metadata = {
        "rows": {"total": len(df), "train": len(train_df), "test": len(test_df)},
        "split": {"type": "time", "test_from": args.test_from, "train_period": period(train_df), "test_period": period(test_df)},
        "cv": f"TimeSeriesSplit(n_splits={config.CV_FOLDS})",
        "pca_components": config.PCA_COMPONENTS,
        "embedding_model_id": config.EMBEDDING_MODEL_ID,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "reading_time_words_per_minute": config.WORDS_PER_MINUTE,
        "targets": summaries,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nМодели — в {registry.root}, metadata.json и test_predictions.parquet — в {out}")


if __name__ == "__main__":
    main()
