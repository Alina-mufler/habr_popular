"""Celery: расписание ссылается на зарегистрированные задачи, блокировка не дает запустить задачу дважды."""

from __future__ import annotations

import pytest

from src.online_store import get_redis_client
from src.worker import app, single_run


def test_beat_schedule_uses_registered_tasks() -> None:
    schedule = app.conf.beat_schedule
    assert {entry["task"] for entry in schedule.values()} == {"habr.ingest_daily", "habr.refresh_hubs", "habr.retrain"}
    assert all(entry["task"] in app.tasks for entry in schedule.values())
    assert app.conf.broker_transport_options["visibility_timeout"] > app.conf.task_time_limit


def test_single_run_lock() -> None:
    try:
        get_redis_client().ping()
    except Exception:
        pytest.skip("Redis недоступен")
    with single_run("pytest-lock", timeout=30) as first:
        with single_run("pytest-lock", timeout=30) as second:
            assert first is True and second is False
    with single_run("pytest-lock", timeout=30) as again:
        assert again is True  # после выхода блокировка снята
