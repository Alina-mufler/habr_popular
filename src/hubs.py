"""Каталог хабов Хабра (habr.com/ru/hubs): рейтинг и число подписчиков — обогащение датасета WebScraping."""

from __future__ import annotations

import time

from bs4 import BeautifulSoup
import httpx2
import pandas as pd

BASE_URL = "https://habr.com/ru/hubs/page{page}/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) HabrPopularityML/0.1",
    "Accept-Language": "ru-RU,ru;q=0.9",
}


def parse_subscribers(raw_value: str) -> int:
    text = raw_value.strip().replace("\xa0", "").replace(" ", "").replace(",", ".").upper()
    if not text:
        return 0
    if text.endswith("M"):
        return int(float(text[:-1]) * 1_000_000)
    if text.endswith("K"):
        return int(float(text[:-1]) * 1_000)
    return int(float(text))


def parse_rating(raw_value: str) -> float:
    text = raw_value.strip().replace("\xa0", "").replace(" ", "").replace(",", ".")
    return float(text) if text else 0.0


def parse_page(html: str) -> list[dict[str, object]]:
    soup = BeautifulSoup(html, "html.parser")
    hubs: list[dict[str, object]] = []

    for card in soup.select("div.tm-hubs-list__category-wrapper"):
        link = card.select_one("a.tm-hub__title")
        if link is None:
            continue

        href = str(link.get("href", "")).strip("/")
        parts = href.split("/")
        if len(parts) < 3 or parts[1] != "hubs":
            continue
        alias = parts[2]
        title = link.get_text(strip=True)

        rating_el = card.select_one("div.tm-hub__rating")
        subs_el = card.select_one("div.tm-hub__subscribers")
        rating = parse_rating(rating_el.get_text(strip=True)) if rating_el else 0.0
        subscribers = parse_subscribers(subs_el.get_text(strip=True)) if subs_el else 0

        hubs.append(
            {
                "alias": alias,
                "title": title,
                "subscribers": subscribers,
                "rating": rating,
            }
        )

    return hubs


def scrape_hubs(delay: float) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    page = 1

    with httpx2.Client(headers=HEADERS, timeout=20.0, follow_redirects=True) as client:
        while True:
            url = BASE_URL.format(page=page)
            resp = client.get(url)
            if resp.status_code == 404:
                break
            resp.raise_for_status()

            page_hubs = parse_page(resp.text)
            if not page_hubs:
                break

            rows.extend(page_hubs)
            print(f"Страница {page}: собрано {len(page_hubs)} хабов")
            page += 1
            if delay > 0:
                time.sleep(delay)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["alias"]).reset_index(drop=True)
    return df
