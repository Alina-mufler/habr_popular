"""Признаки модели: списки колонок, препроцессор, загрузка ML-витрины и разбиение по времени."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import EMBEDDING_DIM, PCA_COMPONENTS
from src.db import connect

NUMERIC_FEATURES = [
    "reading_time",
    "headings_count",
    "code_blocks_count",
    "hubs_count",
    "tags_count",
    "is_corporative",
    "min_hub_subscribers",
    "max_hub_subscribers",
    "sum_hub_subscribers",
    "min_hub_rating",
    "max_hub_rating",
    "avg_hub_rating",
    "pub_hour",
]

CATEGORICAL_FEATURES = ["pub_day"]
DAYS_OF_WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
EMBEDDING_COLS = [f"emb_{i}" for i in range(EMBEDDING_DIM)]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + EMBEDDING_COLS  # все входы модели


def parse_pgvector(vec_text: str) -> np.ndarray:
    return np.fromstring(vec_text.strip("[]"), sep=",", dtype=np.float32)


def build_preprocessor(use_embeddings: bool, pca_components: int = PCA_COMPONENTS) -> ColumnTransformer:
    transformers: list[tuple[str, object, list[str]]] = [
        ("num", StandardScaler(), NUMERIC_FEATURES),
        (
            "cat",
            OneHotEncoder(
                categories=[DAYS_OF_WEEK],
                handle_unknown="ignore",
                sparse_output=False,
            ),
            CATEGORICAL_FEATURES,
        ),
    ]
    if use_embeddings:
        transformers.append(
            ("emb", PCA(n_components=pca_components, random_state=42), EMBEDDING_COLS)
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def load_ml_dataset() -> pd.DataFrame:
    """Витрина features.articles_ml (только строки с эмбеддингом), отсортированная по дате публикации."""
    query = """
        SELECT
            id,
            title,
            published_at,
            favorites_count,
            score,
            reading_count,
            reading_time,
            headings_count,
            code_blocks_count,
            hubs_count,
            tags_count,
            is_corporative::INTEGER AS is_corporative,
            min_hub_subscribers,
            max_hub_subscribers,
            sum_hub_subscribers,
            min_hub_rating,
            max_hub_rating,
            avg_hub_rating,
            pub_hour,
            pub_day,
            embedding::text AS embedding_text
        FROM features.articles_ml
        WHERE embedding IS NOT NULL
        ORDER BY published_at, id;
    """
    with connect() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            cols = [d.name for d in cur.description]
            rows = cur.fetchall()

    if not rows:
        raise RuntimeError(
            "В features.articles_ml нет строк с заполненными эмбеддингами. Выполните uv run embed."
        )

    base_df = pd.DataFrame(rows, columns=cols)
    emb_matrix = np.vstack([parse_pgvector(text) for text in base_df.pop("embedding_text")])
    emb_df = pd.DataFrame(emb_matrix, columns=EMBEDDING_COLS, index=base_df.index)
    return pd.concat([base_df, emb_df], axis=1)


def period(df: pd.DataFrame) -> list[str]:
    """Первая и последняя дата публикации в выборке (для отчетов и info.json моделей)."""
    return [f"{df['published_at'].min():%Y-%m-%d}", f"{df['published_at'].max():%Y-%m-%d}"]


def time_split(df: pd.DataFrame, test_from: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train — статьи до test_from (UTC), test — с этой даты. Обе части отсортированы по времени."""
    border = pd.Timestamp(test_from, tz="UTC")
    published = pd.to_datetime(df["published_at"], utc=True)
    train_df = df[published < border].sort_values("published_at")
    test_df = df[published >= border].sort_values("published_at")
    if train_df.empty or test_df.empty:
        raise ValueError(f"Пустая выборка при разбиении по дате {test_from}: train={len(train_df)}, test={len(test_df)}")
    return train_df, test_df
