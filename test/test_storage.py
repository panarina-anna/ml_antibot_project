"""Проверка загрузки порции на временной базе, без изменения рабочей истории."""
import json
import sqlite3

import pandas as pd
import pytest

from src.config import INCOMING_DIR
from src.features import ALL_FEATURES
from src.process_batch import update_batch
from src.storage import history


@pytest.fixture
def batch(tmp_path):
    source = INCOMING_DIR / "batch_01.csv"
    if not source.exists():
        pytest.skip("Сначала создайте порции данных.")
    path = tmp_path / source.name
    path.write_bytes(source.read_bytes())
    return path, tmp_path / "test.db"


def test_repeated_batch(batch):
    path, db_path = batch
    assert update_batch(path, db_path) == "ok"
    assert update_batch(path, db_path) == "skipped"
    with sqlite3.connect(db_path) as db:
        data = history(db)
        assert len(data) == 1
        assert data.iloc[0]["n_sessions"] == len(pd.read_csv(path))
        assert not data.iloc[0]["has_labels"]
        assert "recall" not in data
        assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2
        n = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        assert n == data.iloc[0]["n_sessions"]
        saved = db.execute("SELECT features FROM sessions_features LIMIT 1").fetchone()[0]
        assert list(json.loads(saved)) == ALL_FEATURES


def test_bad_input(batch):
    path, db_path = batch
    frame = pd.read_csv(path).iloc[:100].copy()
    frame.loc[1, "cookie_id"] = frame.loc[0, "cookie_id"]
    frame.loc[2, "window_end_ts"] = "2026-04-19"
    frame.to_csv(path, index=False)
    assert update_batch(path, db_path) == "rejected"
    with sqlite3.connect(db_path) as db:
        message = db.execute("SELECT message FROM runs").fetchone()[0]
        assert all(code in message for code in ["Q2", "Q3", "Q4"])
        assert history(db).empty
        assert db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0


def test_name_conflict(batch):
    path, db_path = batch
    assert update_batch(path, db_path) == "ok"
    frame = pd.read_csv(path)
    frame.iloc[:-1].to_csv(path, index=False)
    assert update_batch(path, db_path) == "rejected"
    with sqlite3.connect(db_path) as db:
        assert history(db).iloc[0]["n_sessions"] == len(frame)
