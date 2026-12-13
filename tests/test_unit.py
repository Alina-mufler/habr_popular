"""Unit-тесты библиотеки src/ и Pydantic-схем API (без БД и сети)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import ValidationError
import pytest

import joblib
from sklearn.linear_model import Ridge

from api.schemas import PredictRequest
from src.config import WORDS_PER_MINUTE, postgres_url
from src.db import format_vector, to_bool_or_none, to_int_or_none, to_str_list, to_str_or_none, to_timestamp_or_none
from src.embeddings import build_article_text
from src.evaluation import evaluate_regression, paired_t_test, r2_transformed, verify_export
from src.features import CATEGORICAL_FEATURES, EMBEDDING_COLS, NUMERIC_FEATURES, build_preprocessor, parse_pgvector, time_split
from src.habr_api import chunk_starts, parse_article, window_bounds
from src.hubs import parse_page, parse_rating, parse_subscribers
from src.models import build_model, model_specs, signed_expm1, signed_log1p, target_transform
from src.text import count_words, estimate_reading_time, extract_text_features, html_to_markdown


def make_feature_frame(n: int, seed: int = 42, with_embeddings: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {
        "reading_time": rng.uniform(1, 20, size=n),
        "headings_count": rng.integers(0, 10, size=n),
        "code_blocks_count": rng.integers(0, 5, size=n),
        "hubs_count": rng.integers(1, 5, size=n),
        "tags_count": rng.integers(1, 8, size=n),
        "is_corporative": rng.integers(0, 2, size=n),
        "min_hub_subscribers": rng.integers(10_000, 100_000, size=n),
        "max_hub_subscribers": rng.integers(100_000, 500_000, size=n),
        "sum_hub_subscribers": rng.integers(150_000, 900_000, size=n),
        "min_hub_rating": rng.uniform(10, 100, size=n),
        "max_hub_rating": rng.uniform(100, 500, size=n),
        "avg_hub_rating": rng.uniform(50, 300, size=n),
        "pub_hour": rng.integers(0, 24, size=n),
        "pub_day": [["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i % 7] for i in range(n)],
    }
    if with_embeddings:
        for col in EMBEDDING_COLS:
            data[col] = rng.normal(size=n).astype(np.float32)
    return pd.DataFrame(data)


def test_postgres_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "u1")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p1")
    monkeypatch.setenv("POSTGRES_DB", "db1")
    monkeypatch.setenv("POSTGRES_HOST", "dbhost")
    monkeypatch.setenv("POSTGRES_PORT", "5439")
    assert postgres_url() == "postgresql://u1:p1@dbhost:5439/db1"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("140K", 140_000),
        ("1.2M", 1_200_000),
        ("850", 850),
        (" 3,5K ", 3_500),
        ("", 0),
    ],
)
def test_parse_subscribers(raw: str, expected: int) -> None:
    assert parse_subscribers(raw) == expected


def test_parse_rating() -> None:
    assert parse_rating("3000.52") == pytest.approx(3000.52)
    assert parse_rating("12,5") == pytest.approx(12.5)
    assert parse_rating("") == 0.0


def test_parse_hubs_page() -> None:
    html = """
    <div class="tm-hubs-list__category-wrapper">
      <a class="tm-hub__title" href="/ru/hubs/postgresql/"><span>PostgreSQL</span></a>
      <div class="tm-hub__rating">84.55</div>
      <div class="tm-hub__subscribers">108K</div>
    </div>
    <div class="tm-hubs-list__category-wrapper">
      <a class="tm-hub__title" href="/ru/hubs/python/"><span>Python</span></a>
      <div class="tm-hub__rating">1200.4</div>
      <div class="tm-hub__subscribers">320K</div>
    </div>
    """
    hubs = parse_page(html)
    assert len(hubs) == 2
    assert hubs[0] == {"alias": "postgresql", "title": "PostgreSQL", "subscribers": 108_000, "rating": 84.55}
    assert hubs[1]["alias"] == "python"
    assert hubs[1]["subscribers"] == 320_000


def test_build_article_text_and_format_vector() -> None:
    text = build_article_text(
        title="SQL-запросы",
        hubs_info=[{"title": "PostgreSQL"}, {"title": "SQL"}],
        text_markdown="Привет,\n   Хабр!   Это   тест.",
        max_chars=50,
    )
    assert "Заголовок: SQL-запросы" in text
    assert "Хабы: PostgreSQL, SQL" in text
    assert "Привет, Хабр! Это тест." in text

    no_hubs = build_article_text("Заголовок", [], "Текст", max_chars=20)
    assert "Хабы:" not in no_hubs and "Теги:" not in no_hubs

    with_tags = build_article_text("SQL", [{"title": "PostgreSQL"}], "Длинный текст", tags=["sql", " orm "])
    assert with_tags.index("Теги: sql, orm") < with_tags.index("Хабы:") < with_tags.index("Текст:")

    vec_str = format_vector(np.array([0.5, -0.25], dtype=np.float32))
    assert vec_str == "[0.500000,-0.250000]"


def test_pgvector_parse() -> None:
    parsed = parse_pgvector("[0.1,-0.2,0.3]")
    assert parsed.dtype == np.float32
    assert np.allclose(parsed, [0.1, -0.2, 0.3])


def test_build_preprocessor_and_pipeline() -> None:
    n = 12
    df = make_feature_frame(n)
    prep_tab = build_preprocessor(use_embeddings=False)
    out_tab = prep_tab.fit_transform(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    assert out_tab.shape == (n, len(NUMERIC_FEATURES) + 7)

    prep_emb = build_preprocessor(use_embeddings=True, pca_components=4)
    out_emb = prep_emb.fit_transform(df)
    assert out_emb.shape == (n, len(NUMERIC_FEATURES) + 7 + 4)

    assert [s[0] for s in model_specs()] == ["Ridge", "RandomForest", "LightGBM", "XGBoost"]

def test_target_transforms_and_metrics() -> None:
    arr = np.array([-46.0, -1.0, 0.0, 5.0, 331.0])
    assert np.allclose(signed_expm1(signed_log1p(arr)), arr)
    assert target_transform("score")[0] is signed_log1p
    assert target_transform("favorites_count")[0] is np.log1p and target_transform("reading_count")[0] is np.log1p

    y = np.array([0.0, 10.0, 50.0, 100.0])
    assert r2_transformed("favorites_count", y, y) == pytest.approx(1.0)
    assert evaluate_regression("reading_count", y, y) == {"r2_log": 1.0, "mae": 0.0, "medae": 0.0}
    assert evaluate_regression("score", np.array([-5.0, 0.0, 10.0]), np.array([-5.0, 0.0, 10.0]))["r2_log"] == 1.0

    h = paired_t_test(np.array([0.5, 0.6, 0.55, 0.62]), np.array([0.4, 0.45, 0.41, 0.5]))
    assert h["delta_cv"] > 0 and h["confirmed"] is True


def test_extract_text_features() -> None:
    md = (
        "# Заголовок 1\n"
        "Текст статьи " * 120
        + "\n## Заголовок 2\n"
        "```python\nprint('ok')\n```\n"
        "[code]\nSELECT 1;\n[/code]\n"
        "### Подраздел\n"
    )
    feats = extract_text_features(md)
    assert feats["headings_count"] == 3
    assert feats["code_blocks_count"] == 2
    assert feats["reading_time"] == pytest.approx(count_words(md) / WORDS_PER_MINUTE, abs=0.01)
    # неразрывный пробел разделяет слова так же, как в SQL-версии
    assert count_words("раз\u00a0два три") == 3
    assert estimate_reading_time("слово " * 230) == pytest.approx(1.0)

def test_predict_request_validation() -> None:
    valid = PredictRequest(
        title="Оптимизация PostgreSQL",
        text_markdown="Подробный разбор индексов в PostgreSQL. " * 5,
        hubs=["postgresql"],
        tags=["sql"],
        pub_day="Mon",
        pub_hour=10,
    )
    assert valid.pub_day == "Mon"

    with pytest.raises(ValidationError):
        PredictRequest(title="Hi", text_markdown="short", hubs=[], pub_day="Invalid", pub_hour=25)


def test_load_raw_converters() -> None:
    assert to_str_list(["a", None, 2]) == ["a", "2"]
    assert to_str_list(np.array(["x", "y"])) == ["x", "y"]
    assert to_str_list(None) == []
    assert to_str_list(123) == []

    assert to_int_or_none(None) is None
    assert to_int_or_none(np.nan) is None
    assert to_int_or_none("42") == 42

    assert to_str_or_none(None) is None
    assert to_str_or_none(np.nan) is None
    assert to_str_or_none(99) == "99"


def test_build_model_time_split_and_verify_export(tmp_path) -> None:
    X = make_feature_frame(40, seed=7, with_embeddings=False)
    y = np.random.default_rng(7).integers(-5, 80, size=40).astype(float)

    for target in ("favorites_count", "score", "reading_count"):
        y_t = np.abs(y) if target != "score" else y
        model = build_model(Ridge(alpha=1.0), use_embeddings=False, target=target).fit(X.iloc[:30], y_t[:30])
        pred = model.predict(X.iloc[30:])
        assert pred.shape == (10,)
        if target != "score":
            assert np.all(pred > -1.0)  # expm1 от любого log-прогноза > -1; в API прогноз обрезается до 0

    model_file = tmp_path / "m.joblib"
    joblib.dump(model, model_file)
    verify_export(model_file, X.iloc[30:], model.predict(X.iloc[30:]))

    df = pd.DataFrame({"published_at": pd.date_range("2026-10-20", periods=10, freq="D", tz="UTC"), "v": range(10)})
    train_df, test_df = time_split(df, "2026-10-26")
    assert len(train_df) == 6 and len(test_df) == 4
    with pytest.raises(ValueError):
        time_split(df, "2027-01-01")


def test_collect_parse_article() -> None:
    data = {
        "id": "1000004",
        "postType": "article",
        "lang": "ru",
        "titleHtml": "Тест &amp; проверка",
        "timePublished": "2026-02-16T11:40:31+00:00",
        "textHtml": "<h2>Раздел</h2><p>Текст статьи</p><pre><code>print(1)</code></pre>",
        "leadData": {"textHtml": "<p>Лид</p>"},
        "author": {"alias": "dev", "fullname": "Иван Петров"},
        "hubs": [
            {"alias": "python", "type": "collective", "title": "Python"},
            {"alias": "otus", "type": "corporative", "title": "OTUS"},
        ],
        "flows": [{"alias": "develop"}],
        "tags": [{"titleHtml": "python"}, {"titleHtml": "C&amp;C"}],
        "readingTime": 3,
        "isCorporative": False,
        "statistics": {
            "favoritesCount": 12,
            "score": 7,
            "votesCount": 9,
            "votesCountPlus": 8,
            "votesCountMinus": 1,
            "readingCount": 1500,
            "commentsCount": 4,
        },
    }
    row = parse_article(data, collected_at=1_800_000_000)
    assert row is not None
    assert row["id"] == 1000004
    assert row["title"] == "Тест & проверка"
    assert row["author"] == "Иван Петров (dev)" and row["author_alias"] == "dev"
    assert row["time_published"] == 1771242031
    assert row["hubs"] == ["python", "otus"] and row["hub_titles"] == ["Python", "OTUS"]
    assert row["is_corporative"] is True  # корпоративный хаб
    assert row["tags"] == ["python", "C&C"]
    assert "[code]" in row["text_markdown"] and "## Раздел" in row["text_markdown"]
    assert row["favorites_count"] == 12 and row["votes_plus"] == 8

    assert parse_article({**data, "postType": "news"}, collected_at=0) is None
    assert parse_article({**data, "textHtml": ""}, collected_at=0) is None


def test_load_raw_bool_and_timestamp() -> None:
    assert to_bool_or_none(None) is None and to_bool_or_none(np.True_) is True
    assert to_timestamp_or_none(None) is None
    assert to_timestamp_or_none(1771242031).year == 2026


def test_collect_window_and_chunks() -> None:
    ts_from, ts_to = window_bounds("2026-09-01", "2026-11-22")
    assert ts_to - ts_from == 83 * 86400
    assert chunk_starts(1_058_300, 1_060_100, 1000) == [1_058_000, 1_059_000, 1_060_000]

def test_collect_html_to_markdown_has_no_state_between_documents() -> None:
    first = html_to_markdown('<p>Используем <abbr title="Bitrix result">arResult</abbr> в шаблоне</p>')
    second = html_to_markdown("<p>Статья про биткойн</p>")
    assert "*[" not in first
    assert second == "Статья про биткойн"
