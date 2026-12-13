"""Клиент публичного API Хабра (habr.com/kek/v2): запрос и разбор статей, сбор по диапазону ID.

Общее ядро для сбора датасета (steps/collect.py) и Kafka producer (steps/produce.py).

ID статьи выдается при создании черновика и растет вместе с датой. Диапазон ID задается явно:
ID статьи видно в ее адресе (habr.com/ru/articles/<id>/), а дату — на странице статьи.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import time
from typing import Any, Iterator

import httpx2

from src.text import html_to_markdown, html_to_plain

API_URL = "https://habr.com/kek/v2/articles/{article_id}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) HabrPopularityML/0.1",
    "Accept-Language": "ru-RU,ru;q=0.9",
}

RETRY_STATUSES = {429, 500, 502, 503, 504}
MISSING_STATUSES = {403, 404}  # удалена, скрыта или черновик
MAX_FORBIDDEN_SHARE = 0.3  # если в чанке столько 403, считаем, что нас ограничили, и повторяем чанк

# Поля статьи (схема raw.articles и parquet)
ARTICLE_COLUMNS = [
    "id",
    "language",
    "url",
    "title",
    "lead_markdown",
    "text_markdown",
    "author",
    "author_alias",
    "time_published",
    "hubs",
    "hub_titles",
    "is_corporative",
    "flows",
    "tags",
    "reading_time",
    "format",
    "complexity",
    "reading_count",
    "score",
    "votes_count",
    "votes_plus",
    "votes_minus",
    "favorites_count",
    "comments_count",
    "collected_at",
]


# ---------------------------------------------------------------- разбор статьи


def format_author(author: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """-> ('Имя Фамилия (alias)', alias)."""
    if not author:
        return None, None
    alias = author.get("alias")
    fullname = (author.get("fullname") or "").strip()
    if fullname and alias:
        return f"{fullname} ({alias})", alias
    return alias, alias


def parse_article(data: dict[str, Any], collected_at: int) -> dict[str, Any] | None:
    """JSON статьи из API -> строка raw-слоя. None, если это не статья или нет текста."""
    if data.get("postType") != "article":
        return None
    title = html_to_plain(data.get("titleHtml"))
    text_html = data.get("textHtml")
    time_published = data.get("timePublished")
    if not title or not text_html or not time_published:
        return None

    stats = data.get("statistics") or {}
    hubs = data.get("hubs") or []
    author, author_alias = format_author(data.get("author"))
    article_id = int(data["id"])

    return {
        "id": article_id,
        "language": data.get("lang"),
        "url": f"https://habr.com/ru/articles/{article_id}/",
        "title": title,
        "lead_markdown": html_to_markdown((data.get("leadData") or {}).get("textHtml")),
        "text_markdown": html_to_markdown(text_html),
        "author": author,
        "author_alias": author_alias,
        "time_published": int(datetime.fromisoformat(time_published).timestamp()),
        "hubs": [h["alias"] for h in hubs if h.get("alias")],
        "hub_titles": [h.get("title") or h["alias"] for h in hubs if h.get("alias")],
        # флаг статьи или хотя бы один корпоративный хаб (блог компании)
        "is_corporative": bool(data.get("isCorporative")) or any(h.get("type") == "corporative" for h in hubs),
        "flows": [f["alias"] for f in (data.get("flows") or []) if f.get("alias")],
        "tags": [t for t in (html_to_plain(t.get("titleHtml")) for t in (data.get("tags") or [])) if t],
        "reading_time": data.get("readingTime"),
        "format": data.get("format"),
        "complexity": data.get("complexity"),
        "reading_count": stats.get("readingCount"),
        "score": stats.get("score"),
        "votes_count": stats.get("votesCount"),
        "votes_plus": stats.get("votesCountPlus"),
        "votes_minus": stats.get("votesCountMinus"),
        "favorites_count": stats.get("favoritesCount"),
        "comments_count": stats.get("commentsCount"),
        "collected_at": collected_at,
    }


# ---------------------------------------------------------------- HTTP-клиент


class HabrClient:
    """Запросы к API с повторами. Используется как контекстный менеджер."""

    def __init__(self, workers: int = 5, delay: float = 0.15, max_retries: int = 5) -> None:
        self.workers = workers
        self.delay = delay  # пауза после запроса в каждом потоке, с
        self.max_retries = max_retries
        limits = httpx2.Limits(max_connections=workers, max_keepalive_connections=workers)
        self.http = httpx2.Client(headers=HEADERS, timeout=20.0, follow_redirects=True, limits=limits)

    def __enter__(self) -> HabrClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.http.close()

    def fetch(self, article_id: int) -> tuple[int, dict[str, Any] | None]:
        """(HTTP-статус, JSON статьи или None). Статус 0: попытки исчерпаны."""
        for attempt in range(self.max_retries):
            try:
                resp = self.http.get(API_URL.format(article_id=article_id))
            except httpx2.HTTPError:
                time.sleep(2**attempt)
                continue
            time.sleep(self.delay)
            if resp.status_code == 200:
                return 200, resp.json()
            if resp.status_code in MISSING_STATUSES:
                return resp.status_code, None
            if resp.status_code in RETRY_STATUSES:
                time.sleep(2 ** (attempt + 1))
                continue
            return resp.status_code, None
        return 0, None


# ---------------------------------------------------------------- окно дат


def date_to_ts(date_str: str) -> int:
    """'YYYY-MM-DD' -> unix-время начала дня (UTC)."""
    return int(datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc).timestamp())


def window_bounds(date_from: str, date_to: str) -> tuple[int, int]:
    """Окно публикаций [ts_from, ts_to): date_to включительно."""
    return date_to_ts(date_from), date_to_ts(date_to) + 86400


# ---------------------------------------------------------------- сбор чанками


def collect_chunk(client: HabrClient, ids: list[int]) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Параллельно запрашивает ID -> (статьи, счетчик HTTP-статусов)."""
    collected_at = int(time.time())
    rows: list[dict[str, Any]] = []
    status_counts: dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=client.workers) as pool:
        for status, data in pool.map(client.fetch, ids):
            status_counts[status] = status_counts.get(status, 0) + 1
            if data is not None:
                row = parse_article(data, collected_at)
                if row is not None:
                    rows.append(row)
    return rows, status_counts


def chunk_starts(min_id: int, max_id: int, chunk_size: int) -> list[int]:
    """Начала чанков выровнены по chunk_size: при другом окне дат готовые чанки переиспользуются."""
    return list(range(min_id // chunk_size * chunk_size, max_id + 1, chunk_size))


def collect_chunk_patiently(client: HabrClient, ids: list[int]) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """collect_chunk, но если ответов 403 слишком много (нас ограничили), ждет 5 минут и повторяет."""
    while True:
        rows, statuses = collect_chunk(client, ids)
        forbidden_share = statuses.get(403, 0) / len(ids)
        if forbidden_share <= MAX_FORBIDDEN_SHARE:
            return rows, statuses
        print(f"ID {ids[0]}..{ids[-1]}: {forbidden_share:.0%} ответов 403, похоже на ограничение. Пауза 5 мин.")
        time.sleep(300)


def iter_article_chunks(
    client: HabrClient, starts: list[int], chunk_size: int
) -> Iterator[tuple[int, list[dict[str, Any]], dict[int, int]]]:
    """Отдает (начало чанка, статьи, счетчик HTTP-статусов). Статьи не фильтруются по окну дат."""
    for start in starts:
        rows, statuses = collect_chunk_patiently(client, list(range(start, start + chunk_size)))
        yield start, rows, statuses


def iter_mature_articles(
    client: HabrClient,
    start_id: int,
    mature_before_ts: int,
    batch_size: int = 100,
    max_ids: int = 20_000,
    max_missing: int = 1_000,
) -> Iterator[list[dict[str, Any]]]:
    """Идет по ID вверх от start_id и отдает пачки статей, опубликованных до mature_before_ts.

    Останавливается:
    - на первой еще молодой статье: ее и следующие ID соберем в другой день, когда им будет 14 дней;
    - после max_missing подряд ID без ответа 200: дальше ID еще не выданы;
    - после max_ids проверенных ID (ограничение одного запуска).
    """
    missing_run = 0
    for start in range(start_id, start_id + max_ids, batch_size):
        rows, statuses = collect_chunk_patiently(client, list(range(start, start + batch_size)))
        rows = sorted((r for r in rows if r["time_published"] is not None), key=lambda r: r["id"])
        young = [r["id"] for r in rows if r["time_published"] >= mature_before_ts]
        if young:
            yield [r for r in rows if r["id"] < young[0]]
            return
        yield rows
        missing_run = missing_run + batch_size if statuses.get(200, 0) == 0 else 0
        if missing_run >= max_missing:
            return
