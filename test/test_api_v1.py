"""Проверка прогноза по одной сессии с пропусками и без них."""
import json

import pytest

from app import api


@pytest.mark.parametrize("platform", ["android", "ios", "web", "other"])
def test_single_session_matches_pipeline(platform):
    model, _, templates = api.cached_model("v1")
    assert templates is not None
    data = json.loads(api.example.read_text(encoding="utf-8"))
    data["primary_platform"] = platform
    # Значение из предыдущего запроса не должно остаться вместо пропуска.
    for pause in [90, None, 0]:
        data["dt_median"] = pause
        session = api.Session(**data)
        expected = api.score_session(session, model, None)
        actual = api.score_session(session, model, templates)
        assert actual == pytest.approx(expected, rel=0, abs=1e-10)
