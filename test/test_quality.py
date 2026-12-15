"""Проверки Q1–Q8 на искусственных данных. Запуск из корня проекта через pytest."""

import pandas as pd
import pytest

from src.quality import check_and_clean_data


@pytest.fixture
def batch():
    """Для каждого теста создаём 100 сессий с одним событием в каждой."""
    ids = [f"ck_{i}" for i in range(100)]
    sessions = pd.DataFrame({
        "cookie_id": ids,
        "cookie_created_at": "2026-04-01",
        "window_start_ts": "2026-04-20",
        "window_end_ts": "2026-04-21",
    })
    events = pd.DataFrame({
        "cookie_id": ids,
        "event_ts": "2026-04-20 12:00:00",
        "event_name": "item_view",
        "platform": "web",
        "user_agent": "Mozilla/5.0",
        "search_page": 1,
        "pointer_x": 100,
        "pointer_y": 200,
    })
    return sessions, events


def test_valid_batch(batch):
    sessions, events = batch
    original_sessions = sessions.copy()
    original_events = events.copy()

    clean_sessions, clean_events, report = check_and_clean_data(sessions, events)

    assert report["status"] == "ok"
    assert report["errors"] == []
    assert report["warnings"] == []
    assert report["stats"]["anomaly_share"] == 0
    assert len(clean_sessions) == len(clean_events) == 100
    pd.testing.assert_frame_equal(sessions, original_sessions)
    pd.testing.assert_frame_equal(events, original_events)


# Q1–Q4. Блокирующие ошибки

def test_missing_columns(batch):
    sessions, events = batch
    sessions = sessions.drop(columns="cookie_id")
    events = events.drop(columns="event_name")

    _, _, report = check_and_clean_data(sessions, events)

    assert report["status"] == "rejected"
    assert any("Q1:" in msg and "cookie_id" in msg for msg in report["errors"])
    assert any("Q1:" in msg and "event_name" in msg for msg in report["errors"])


def test_duplicate_cookie(batch):
    sessions, events = batch
    # Добавляем повтор, сохраняя 100 уникальных сессий для проверки Q4.
    sessions = pd.concat([sessions, sessions.iloc[:1]], ignore_index=True)

    _, _, report = check_and_clean_data(sessions, events)

    assert report["status"] == "rejected"
    assert len(report["errors"]) == 1
    assert report["errors"][0].startswith("Q2:")


@pytest.mark.parametrize("bad_id", [None, "   "])
def test_invalid_event_cookie(batch, bad_id):
    sessions, events = batch
    events.loc[0, "cookie_id"] = bad_id

    _, _, report = check_and_clean_data(sessions, events)

    assert report["status"] == "rejected"
    assert report["errors"][0].startswith("Q2:")


def test_invalid_timestamp(batch):
    sessions, events = batch
    events.loc[1, "event_ts"] = "2026-04-31 12:00:00"

    _, _, report = check_and_clean_data(sessions, events)

    assert report["status"] == "rejected"
    assert report["errors"][0].startswith("Q3:")


def test_empty_window(batch):
    sessions, events = batch
    sessions.loc[0, "window_end_ts"] = sessions.loc[0, "window_start_ts"]

    _, _, report = check_and_clean_data(sessions, events)

    assert report["status"] == "rejected"
    assert report["errors"][0].startswith("Q3:")


def test_small_batch(batch):
    sessions, events = batch
    _, _, report = check_and_clean_data(sessions.iloc[:99], events.iloc[:99])

    assert report["status"] == "rejected"
    assert report["errors"][0].startswith("Q4:")


# Q5–Q8. Очистка данных и предупреждения

def test_event_window_and_captcha(batch):
    sessions, events = batch
    events.loc[0, "event_ts"] = "2026-04-20 00:00:00"  # Начало входит в окно.
    events.loc[1, "event_ts"] = "2026-04-21 00:00:00"  # Конец не входит.
    events.loc[2, "event_ts"] = "2026-04-19 23:59:59"
    events.loc[3, "event_name"] = "captcha_shown"

    clean_sessions, clean_events, report = check_and_clean_data(sessions, events)

    assert report["status"] == "ok"
    assert report["warnings"][0].startswith("Q5:")
    assert report["stats"]["removed_out_of_window"] == 2
    assert report["stats"]["removed_captcha"] == 1
    assert len(clean_sessions) == 100
    assert len(clean_events) == 97
    assert "ck_0" in clean_events["cookie_id"].values
    assert not clean_events["cookie_id"].isin(["ck_1", "ck_2", "ck_3"]).any()


def test_platform_normalization(batch):
    sessions, events = batch
    events.loc[:4, "platform"] = [" Desktop ", "iPhone", "ANDROID", "unknown", None]

    _, clean_events, report = check_and_clean_data(sessions, events)

    assert report["status"] == "ok"
    assert report["warnings"][0].startswith("Q6:")
    assert clean_events["platform"].head(5).tolist() == [
        "web", "ios", "android", "other", "other"
    ]
    assert report["stats"]["anomaly_share"] == 0.02


def test_numeric_ranges(batch):
    sessions, events = batch
    events.loc[0, "search_page"] = 0
    events.loc[1, "pointer_x"] = -1
    events.loc[2, "pointer_y"] = -5
    events.loc[3, "pointer_x"] = 0

    _, clean_events, report = check_and_clean_data(sessions, events)

    assert report["status"] == "ok"
    assert report["warnings"][0].startswith("Q7:")
    assert pd.isna(clean_events.loc[0, "search_page"])
    assert pd.isna(clean_events.loc[1, "pointer_x"])
    assert pd.isna(clean_events.loc[2, "pointer_y"])
    assert clean_events.loc[3, "pointer_x"] == 0
    assert clean_events.loc[3, "search_page"] == 1


@pytest.mark.parametrize("n_duplicates", [5, 6])
def test_duplicate_events(batch, n_duplicates):
    sessions, events = batch
    # Меняем последние строки на копии первых, сохраняя 100 событий.
    events = pd.concat(
        [events.iloc[:-n_duplicates], events.iloc[:n_duplicates]], ignore_index=True
    )

    _, clean_events, report = check_and_clean_data(sessions, events)

    assert report["status"] == "ok"
    assert report["stats"]["removed_duplicates"] == n_duplicates
    assert len(clean_events) == 100 - n_duplicates
    if n_duplicates == 5:
        assert report["warnings"] == []
    else:
        assert report["warnings"][0].startswith("Q8:")


def test_anomaly_counted_once(batch):
    sessions, events = batch
    events.loc[0, "platform"] = "unknown"
    events.loc[0, "pointer_x"] = -1

    _, _, report = check_and_clean_data(sessions, events)

    assert report["status"] == "ok"
    assert {msg[:2] for msg in report["warnings"]} == {"Q6", "Q7"}
    assert report["stats"]["anomaly_share"] == 0.01


def test_corrupted_csv(batch, tmp_path):
    """Демонстрация отказа в обработке испорченной порции."""
    sessions, events = batch
    sessions.loc[1, "cookie_id"] = sessions.loc[0, "cookie_id"]
    sessions.loc[2, "window_end_ts"] = "2026-04-19"

    path = tmp_path / "batch_corrupted.csv"
    sessions.to_csv(path, index=False)
    damaged = pd.read_csv(path)

    clean_sessions, clean_events, report = check_and_clean_data(damaged, events)

    print(f"\nФайл {path.name}. Статус обработки — {report['status']}")
    for error in report["errors"]:
        print(error)

    assert report["status"] == "rejected"
    assert {msg[:2] for msg in report["errors"]} == {"Q2", "Q3", "Q4"}
    assert clean_sessions.empty
    assert clean_events.empty
