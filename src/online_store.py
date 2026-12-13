"""Online Feature Store на Redis: материализация хабов и признаков статей из PostgreSQL и API для чтения."""

from __future__ import annotations

from typing import Any

import redis

from src.config import REDIS_DB, REDIS_HOST, REDIS_PORT
from src.db import connect

HUB_KEY_PREFIX = "habr:hub:"
HUBS_ZSET_KEY = "habr:hubs:by_subscribers"
ARTICLE_KEY_PREFIX = "habr:article:"
HUB_TITLES_KEY = "habr:hub_titles"  # alias -> название для всех хабов из статей, включая блоги компаний


def get_redis_client() -> redis.Redis:
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, decode_responses=True)


class OnlineFeatureStore:
    """Клиент чтения и материализации онлайн-признаков в Redis."""

    def __init__(self, client: redis.Redis | None = None) -> None:
        self.client = client or get_redis_client()

    def ping(self) -> bool:
        try:
            return bool(self.client.ping())
        except redis.RedisError:
            return False

    def materialize_from_postgres(self, articles_limit: int = 1000) -> dict[str, int]:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT alias, title, subscribers, rating FROM raw.hubs_scraped ORDER BY subscribers DESC;"
                )
                hubs = cur.fetchall()

                # названия из API статей, как в enriched.hubs_info (у блогов компаний в каталоге их нет)
                cur.execute(
                    """
                    SELECT DISTINCT ON (u.alias) u.alias, u.title
                    FROM raw.articles AS a, unnest(a.hubs, a.hub_titles) AS u(alias, title)
                    WHERE u.alias IS NOT NULL AND u.title IS NOT NULL
                    ORDER BY u.alias, a.id DESC;
                    """
                )
                hub_titles = dict(cur.fetchall())

                cur.execute(
                    """
                    SELECT
                        id, title, reading_time, headings_count, code_blocks_count,
                        hubs_count, tags_count,
                        min_hub_subscribers, max_hub_subscribers, sum_hub_subscribers,
                        min_hub_rating, max_hub_rating, avg_hub_rating,
                        pub_hour, pub_day, favorites_count, score, reading_count
                    FROM features.articles_ml
                    ORDER BY id DESC
                    LIMIT %s;
                    """,
                    (articles_limit,),
                )
                article_cols = [d.name for d in cur.description]
                articles = cur.fetchall()

        pipe = self.client.pipeline()
        pipe.delete(HUBS_ZSET_KEY, HUB_TITLES_KEY)
        if hub_titles:
            pipe.hset(HUB_TITLES_KEY, mapping=hub_titles)
        for alias, title, subscribers, rating in hubs:
            key = f"{HUB_KEY_PREFIX}{alias}"
            pipe.hset(
                key,
                mapping={
                    "alias": str(alias),
                    "title": str(title),
                    "subscribers": str(int(subscribers)),
                    "rating": f"{float(rating):.4f}",
                },
            )
            pipe.zadd(HUBS_ZSET_KEY, {str(alias): int(subscribers)})

        for row in articles:
            record = {col: str(val) for col, val in zip(article_cols, row)}
            pipe.hset(f"{ARTICLE_KEY_PREFIX}{record['id']}", mapping=record)

        pipe.execute()
        return {"hubs_materialized": len(hubs), "hub_titles": len(hub_titles), "articles_materialized": len(articles)}

    def get_hubs(self, aliases: list[str]) -> list[dict[str, Any]]:
        clean_aliases = list(dict.fromkeys(a.strip() for a in aliases if a and a.strip()))
        if not clean_aliases:
            return []

        pipe = self.client.pipeline()
        for alias in clean_aliases:
            pipe.hgetall(f"{HUB_KEY_PREFIX}{alias}")
        raw_items = pipe.execute()

        matched: list[dict[str, Any]] = []
        for item in raw_items:
            if not item:
                continue
            matched.append(
                {
                    "alias": item["alias"],
                    "title": item["title"],
                    "subscribers": int(item["subscribers"]),
                    "rating": round(float(item["rating"]), 2),
                }
            )
        matched.sort(key=lambda x: x["subscribers"], reverse=True)
        return matched

    def compute_hub_features(self, aliases: list[str]) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
        matched = self.get_hubs(aliases)
        if not matched:
            return [], {
                "min_hub_subscribers": 0,
                "max_hub_subscribers": 0,
                "sum_hub_subscribers": 0,
                "min_hub_rating": 0.0,
                "max_hub_rating": 0.0,
                "avg_hub_rating": 0.0,
            }

        subs = [int(h["subscribers"]) for h in matched]
        ratings = [float(h["rating"]) for h in matched]
        return matched, {
            "min_hub_subscribers": min(subs),
            "max_hub_subscribers": max(subs),
            "sum_hub_subscribers": sum(subs),
            "min_hub_rating": round(min(ratings), 2),
            "max_hub_rating": round(max(ratings), 2),
            "avg_hub_rating": round(sum(ratings) / len(ratings), 2),
        }

    def hubs_for_embedding(self, aliases: list[str], matched: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Хабы для текста эмбеддинга — как enriched.hubs_info при обучении: хабы каталога по убыванию
        подписчиков, затем остальные (блоги компаний) в исходном порядке с названием из статей."""
        known = {h["alias"] for h in matched}
        rest = [a for a in dict.fromkeys(a.strip() for a in aliases if a and a.strip()) if a not in known]
        titles = self.client.hmget(HUB_TITLES_KEY, rest) if rest else []
        return matched + [{"alias": a, "title": t or a} for a, t in zip(rest, titles)]

    def list_all_hubs(self, limit: int = 500) -> list[dict[str, Any]]:
        aliases = self.client.zrevrange(HUBS_ZSET_KEY, 0, limit - 1)
        return self.get_hubs(list(aliases))

    def get_article_features(self, article_id: int) -> dict[str, Any] | None:
        raw = self.client.hgetall(f"{ARTICLE_KEY_PREFIX}{article_id}")
        if not raw:
            return None
        return {
            "id": int(raw["id"]),
            "title": raw["title"],
            "reading_time": float(raw["reading_time"]),
            "headings_count": int(raw["headings_count"]),
            "code_blocks_count": int(raw["code_blocks_count"]),
            "hubs_count": int(raw["hubs_count"]),
            "tags_count": int(raw["tags_count"]),
            "min_hub_subscribers": int(raw["min_hub_subscribers"]),
            "max_hub_subscribers": int(raw["max_hub_subscribers"]),
            "sum_hub_subscribers": int(raw["sum_hub_subscribers"]),
            "min_hub_rating": float(raw["min_hub_rating"]),
            "max_hub_rating": float(raw["max_hub_rating"]),
            "avg_hub_rating": float(raw["avg_hub_rating"]),
            "pub_hour": int(raw["pub_hour"]),
            "pub_day": raw["pub_day"],
            "favorites_count": int(raw["favorites_count"]),
            "score": int(raw["score"]),
            "reading_count": int(raw["reading_count"]),
        }
