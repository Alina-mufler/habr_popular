-- Расширение pgvector для хранения эмбеддингов статей
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS raw;

CREATE TABLE IF NOT EXISTS raw.articles (
    id              BIGINT PRIMARY KEY,
    language        TEXT,
    url             TEXT,
    title           TEXT,
    lead_markdown   TEXT,
    text_markdown   TEXT,
    author          TEXT,
    time_published  BIGINT,
    hubs            TEXT[],
    flows           TEXT[],
    tags            TEXT[],
    reading_time    INTEGER,
    format          TEXT,
    complexity      TEXT,
    reading_count   INTEGER,
    score           INTEGER,
    votes_count     INTEGER,
    votes_plus      INTEGER,
    votes_minus     INTEGER,
    favorites_count INTEGER,
    comments_count  INTEGER,
    author_alias    TEXT,
    hub_titles      TEXT[],
    is_corporative  BOOLEAN,
    collected_at    TIMESTAMPTZ,
    loaded_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS raw.hubs_scraped (
    alias       TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    subscribers INTEGER NOT NULL DEFAULT 0,
    rating      REAL NOT NULL DEFAULT 0.0,
    scraped_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
