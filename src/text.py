"""Текст статьи: HTML -> markdown и текстовые признаки, одинаковые для обучения и инференса.

Признаки продублированы в SQL (sql/layers.sql, функции схемы enriched) для слоев и витрины.
Тест tests/test_feature_store.py::test_text_features_match_sql проверяет, что Python и SQL совпадают.
"""

from __future__ import annotations

import re

import html2text

from src.config import WORDS_PER_MINUTE

HEADING_RE = re.compile(r"(^|\n)#{1,6}\s+")
# Разделители слов заданы явно (ASCII-пробелы + неразрывный пробел), а не через \s:
# \s в Python и в PostgreSQL по-разному трактует Unicode, а SQL-версия должна совпадать один в один.
WORD_RE = re.compile(r"[^ \t\n\r\f\v ]+")
ABBR_DEFINITION_RE = re.compile(r"^\s*\*\[[^\]\n]*\]:.*$\n?", re.M)


# ---------------------------------------------------------------- HTML -> markdown


def make_html_converter() -> html2text.HTML2Text:
    """Настройки как в rulm/create_habr.py: блоки кода размечены [code]...[/code], заголовки как '# ...'."""
    converter = html2text.HTML2Text()
    converter.body_width = 0
    converter.ignore_links = True
    converter.ignore_images = True
    converter.ignore_tables = True
    converter.ignore_emphasis = True
    converter.mark_code = True
    return converter


def html_to_markdown(html: str | None) -> str:
    """Новый конвертер на каждый документ: HTML2Text хранит состояние между вызовами handle()
    (например, список <abbr>) и при переиспользовании дописывает чужие сокращения в текст.
    Расшифровки сокращений (*[abbr]: ...) — всплывающие подсказки, а не текст статьи: убираем."""
    if not html:
        return ""
    markdown = make_html_converter().handle(html)
    return ABBR_DEFINITION_RE.sub("", markdown).strip()


def html_to_plain(html: str | None) -> str:
    """Заголовки и теги приходят как HTML-строки с сущностями (&amp; и т.п.)."""
    if not html:
        return ""
    return html_to_markdown(html).replace("\n", " ").strip()


# ---------------------------------------------------------------- текстовые признаки


def count_words(text_markdown: str) -> int:
    return len(WORD_RE.findall(text_markdown))


def estimate_reading_time(text_markdown: str) -> float:
    """Время чтения в минутах, без округления до целых (округление выбрасывает информацию)."""
    return round(count_words(text_markdown) / WORDS_PER_MINUTE, 2)


def count_code_blocks(text_markdown: str) -> int:
    """Блоки кода: разметка html2text [code]...[/code] и markdown-ограждения ```."""
    return text_markdown.count("[code]") + text_markdown.count("```") // 2


def count_headings(text_markdown: str) -> int:
    return len(HEADING_RE.findall(text_markdown))


def extract_text_features(text_markdown: str) -> dict[str, float | int]:
    return {
        "reading_time": estimate_reading_time(text_markdown),
        "headings_count": count_headings(text_markdown),
        "code_blocks_count": count_code_blocks(text_markdown),
    }
