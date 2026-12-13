CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS features;

-- 0. Текстовые признаки: те же формулы, что в src/text_features.py (совпадение проверяет тест).
-- Разделители слов заданы явно (ASCII-пробелы + неразрывный пробел), как в Python.
CREATE OR REPLACE FUNCTION enriched.count_words(md TEXT)
RETURNS INTEGER
LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$
    SELECT regexp_count(COALESCE(md, ''), '[^ \t\n\r\f\v ]+')::INTEGER;
$$;

-- Время чтения в минутах: слова / 230 (подобрано по readingTime Хабра), без округления до целых
CREATE OR REPLACE FUNCTION enriched.reading_time_minutes(md TEXT)
RETURNS DOUBLE PRECISION
LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$
    SELECT round(enriched.count_words(md) / 230.0, 2)::DOUBLE PRECISION;
$$;

-- Блоки кода: разметка html2text [code]...[/code] и markdown-ограждения ```
CREATE OR REPLACE FUNCTION enriched.count_code_blocks(md TEXT)
RETURNS INTEGER
LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$
    SELECT ((char_length(COALESCE(md, '')) - char_length(replace(COALESCE(md, ''), '[code]', ''))) / 6
          + (char_length(COALESCE(md, '')) - char_length(replace(COALESCE(md, ''), '```', ''))) / 6)::INTEGER;
$$;

CREATE OR REPLACE FUNCTION enriched.count_headings(md TEXT)
RETURNS INTEGER
LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$
    SELECT regexp_count(COALESCE(md, ''), '(^|\n)#{1,6}\s+')::INTEGER;
$$;

-- 1. Слой CLEANED (VIEW): фильтрация (ru, непустые заголовок и текст от 300 символов, валидные таргеты)
-- Убраны технические поля (url, flows, format, complexity, collected_at)
CREATE OR REPLACE VIEW cleaned.articles AS
SELECT
    id,
    btrim(title) AS title,
    COALESCE(btrim(lead_markdown), '') AS lead_markdown,
    btrim(text_markdown) AS text_markdown,
    author_alias,
    to_timestamp(time_published) AS published_at,
    COALESCE(hubs, ARRAY[]::TEXT[]) AS hubs,
    COALESCE(hub_titles, hubs, ARRAY[]::TEXT[]) AS hub_titles,
    COALESCE(tags, ARRAY[]::TEXT[]) AS tags,
    COALESCE(is_corporative, FALSE) AS is_corporative,
    favorites_count,
    score,
    reading_count,
    COALESCE(votes_plus, 0) AS votes_plus,
    COALESCE(votes_minus, 0) AS votes_minus,
    COALESCE(comments_count, 0) AS comments_count
FROM raw.articles
WHERE language = 'ru'
  AND time_published IS NOT NULL
  AND title IS NOT NULL
  AND btrim(title) <> ''
  AND text_markdown IS NOT NULL
  AND char_length(btrim(text_markdown)) >= 300
  AND favorites_count >= 0
  AND score IS NOT NULL
  AND reading_count > 0;

-- 2. Слой ENRICHED (VIEW): три таргета (favorites_count — закладки, score — итоговый рейтинг из API Хабра,
-- reading_count — просмотры),
-- хабы в hubs_info (JSONB: названия из API, подписчики и рейтинг из raw.hubs_scraped; у корпоративных
-- блогов подписчиков в каталоге нет -> NULL) и допубликационные признаки (без Data Leakage)
CREATE OR REPLACE VIEW enriched.articles AS
WITH hub_json AS (
    SELECT
        c.id,
        COALESCE(
            jsonb_agg(
                jsonb_build_object(
                    'alias', u.alias,
                    'title', COALESCE(u.title, h.title, u.alias),
                    'subscribers', h.subscribers,
                    'rating', h.rating
                )
                ORDER BY h.subscribers DESC NULLS LAST, u.ord
            ) FILTER (WHERE u.alias IS NOT NULL),
            '[]'::jsonb
        ) AS hubs_info
    FROM cleaned.articles AS c
    LEFT JOIN LATERAL unnest(c.hubs, c.hub_titles) WITH ORDINALITY AS u(alias, title, ord) ON TRUE
    LEFT JOIN raw.hubs_scraped AS h ON h.alias = u.alias
    GROUP BY c.id
)
SELECT
    c.id,
    c.title,
    c.text_markdown,
    c.tags,
    hj.hubs_info,
    c.is_corporative,
    c.published_at,
    c.favorites_count,
    c.score,
    c.reading_count,
    enriched.reading_time_minutes(c.text_markdown) AS reading_time,
    (enriched.count_code_blocks(c.text_markdown) > 0) AS has_code,
    enriched.count_code_blocks(c.text_markdown) AS code_blocks_count,
    enriched.count_headings(c.text_markdown) AS headings_count,
    COALESCE(array_length(c.hubs, 1), 0) AS hubs_count,
    COALESCE(array_length(c.tags, 1), 0) AS tags_count,
    EXTRACT(HOUR FROM c.published_at AT TIME ZONE 'Europe/Moscow')::INTEGER AS pub_hour,
    (ARRAY['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])[
        EXTRACT(ISODOW FROM c.published_at AT TIME ZONE 'Europe/Moscow')::INTEGER
    ] AS pub_day,
    (EXTRACT(ISODOW FROM c.published_at AT TIME ZONE 'Europe/Moscow') IN (6, 7)) AS is_weekend
FROM cleaned.articles AS c
JOIN hub_json AS hj ON hj.id = c.id;

-- 3. Слой FEATURES: ML-витрина с числовыми агрегатами хабов, тремя таргетами, датой публикации
-- (для разбиения train/test по времени) и колонкой pgvector
CREATE TABLE IF NOT EXISTS features.articles_ml (
    id                  BIGINT PRIMARY KEY,
    title               TEXT NOT NULL,
    published_at        TIMESTAMPTZ NOT NULL,
    favorites_count     INTEGER NOT NULL,
    score               INTEGER NOT NULL,
    reading_count       INTEGER NOT NULL,
    reading_time        DOUBLE PRECISION NOT NULL,
    headings_count      INTEGER NOT NULL,
    code_blocks_count   INTEGER NOT NULL,
    hubs_count          INTEGER NOT NULL,
    tags_count          INTEGER NOT NULL,
    is_corporative      BOOLEAN NOT NULL,
    min_hub_subscribers INTEGER NOT NULL,
    max_hub_subscribers INTEGER NOT NULL,
    sum_hub_subscribers INTEGER NOT NULL,
    min_hub_rating      DOUBLE PRECISION NOT NULL,
    max_hub_rating      DOUBLE PRECISION NOT NULL,
    avg_hub_rating      DOUBLE PRECISION NOT NULL,
    pub_hour            INTEGER NOT NULL,
    pub_day             TEXT NOT NULL,
    embedding           vector(1024)
);

CREATE INDEX IF NOT EXISTS idx_features_articles_ml_published_at ON features.articles_ml (published_at);

CREATE OR REPLACE FUNCTION features.refresh_articles_ml(
    p_from TIMESTAMPTZ DEFAULT NULL,
    p_to   TIMESTAMPTZ DEFAULT NULL
)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_affected INTEGER;
BEGIN
    IF p_from IS NULL AND p_to IS NULL THEN
        DELETE FROM features.articles_ml AS m
        WHERE NOT EXISTS (
            SELECT 1 FROM enriched.articles AS e WHERE e.id = m.id
        );
    END IF;

    WITH scoped AS (
        SELECT e.*
        FROM enriched.articles AS e
        WHERE (p_from IS NULL OR e.published_at >= p_from)
          AND (p_to IS NULL OR e.published_at <= p_to)
    ),
    hub_metrics AS (
        -- агрегаты только по хабам из каталога (у корпоративных блогов subscribers = NULL)
        SELECT
            s.id,
            COALESCE(MIN((item->>'subscribers')::INTEGER), 0) AS min_hub_subscribers,
            COALESCE(MAX((item->>'subscribers')::INTEGER), 0) AS max_hub_subscribers,
            COALESCE(SUM((item->>'subscribers')::INTEGER), 0) AS sum_hub_subscribers,
            COALESCE(MIN((item->>'rating')::DOUBLE PRECISION), 0.0) AS min_hub_rating,
            COALESCE(MAX((item->>'rating')::DOUBLE PRECISION), 0.0) AS max_hub_rating,
            COALESCE(AVG((item->>'rating')::DOUBLE PRECISION), 0.0) AS avg_hub_rating
        FROM scoped AS s
        LEFT JOIN LATERAL jsonb_array_elements(s.hubs_info) AS item ON TRUE
        GROUP BY s.id
    )
    INSERT INTO features.articles_ml (
        id, title, published_at, favorites_count, score, reading_count,
        reading_time, headings_count, code_blocks_count,
        hubs_count, tags_count, is_corporative,
        min_hub_subscribers, max_hub_subscribers, sum_hub_subscribers,
        min_hub_rating, max_hub_rating, avg_hub_rating,
        pub_hour, pub_day
    )
    SELECT
        s.id, s.title, s.published_at, s.favorites_count, s.score, s.reading_count,
        s.reading_time, s.headings_count, s.code_blocks_count,
        s.hubs_count, s.tags_count, s.is_corporative,
        hm.min_hub_subscribers, hm.max_hub_subscribers, hm.sum_hub_subscribers,
        hm.min_hub_rating, hm.max_hub_rating, hm.avg_hub_rating,
        s.pub_hour, s.pub_day
    FROM scoped AS s
    JOIN hub_metrics AS hm ON hm.id = s.id
    ON CONFLICT (id) DO UPDATE SET
        title = EXCLUDED.title,
        published_at = EXCLUDED.published_at,
        favorites_count = EXCLUDED.favorites_count,
        score = EXCLUDED.score,
        reading_count = EXCLUDED.reading_count,
        reading_time = EXCLUDED.reading_time,
        headings_count = EXCLUDED.headings_count,
        code_blocks_count = EXCLUDED.code_blocks_count,
        hubs_count = EXCLUDED.hubs_count,
        tags_count = EXCLUDED.tags_count,
        is_corporative = EXCLUDED.is_corporative,
        min_hub_subscribers = EXCLUDED.min_hub_subscribers,
        max_hub_subscribers = EXCLUDED.max_hub_subscribers,
        sum_hub_subscribers = EXCLUDED.sum_hub_subscribers,
        min_hub_rating = EXCLUDED.min_hub_rating,
        max_hub_rating = EXCLUDED.max_hub_rating,
        avg_hub_rating = EXCLUDED.avg_hub_rating,
        pub_hour = EXCLUDED.pub_hour,
        pub_day = EXCLUDED.pub_day;

    GET DIAGNOSTICS v_affected = ROW_COUNT;
    RETURN v_affected;
END;
$$;
