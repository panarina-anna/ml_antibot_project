"""Проверки API. Порция загружается в отдельную временную базу."""
import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app import api
from src.config import INCOMING_DIR
from src.process_batch import update_batch


@pytest.fixture(scope="module")
def batch_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("api") / "test.db"
    assert update_batch(INCOMING_DIR / "batch_01.csv", path) == "ok"
    # Повторный запуск не должен подменять последнюю принятую порцию.
    assert update_batch(INCOMING_DIR / "batch_01.csv", path) == "skipped"
    return path


@pytest.fixture
def client(batch_db, monkeypatch):
    monkeypatch.setattr(api, "DB_PATH", batch_db)
    with TestClient(api.app) as service:
        yield service


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    version = api.read_current()["active_version"]
    assert response.json() == {"status": "ok", "model_version": version}


def test_metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["batch"] == "batch_01"
    assert data["n_sessions"] == 1228
    if data["model_version"] == "v1":
        assert data["n_predicted_bots"] == 116
    assert data["predicted_bot_share"] == pytest.approx(data["n_predicted_bots"] / 1228)
    assert data["has_labels"] is False
    assert "recall" not in data


@pytest.mark.parametrize("flag", [0, 1])
def test_predict_matches_batch(client, batch_db, flag):
    with closing(sqlite3.connect(batch_db)) as db:
        key, raw, score, version = db.execute("""
            SELECT cookie_id, features, probability, model_version
            FROM sessions_features JOIN predictions USING (batch, cookie_id)
            WHERE flag = ? ORDER BY cookie_id LIMIT 1
        """, (flag,)).fetchone()
    response = client.post("/predict", json={"cookie_id": key, **json.loads(raw)})
    assert response.status_code == 200
    result = response.json()
    assert result["cookie_id"] == key
    assert result["probability"] == pytest.approx(score, abs=1e-10)
    assert result["flag"] == flag
    assert result["model_version"] == version


def test_invalid_fields(client):
    data = json.loads(api.example.read_text(encoding="utf-8"))
    data.update(events_count=-1, primary_platform="unknown", contact_share=1.5)
    response = client.post("/predict", json=data)
    assert response.status_code == 422
    fields = {e["loc"][-1] for e in response.json()["detail"]}
    assert fields == {"events_count", "primary_platform", "contact_share"}


def test_wrong_type_and_missing_field(client):
    data = json.loads(api.example.read_text(encoding="utf-8"))
    del data["dt_mean"]
    data["events_count"] = "24"
    response = client.post("/predict", json=data)
    assert response.status_code == 422
    fields = {e["loc"][-1] for e in response.json()["detail"]}
    assert fields == {"dt_mean", "events_count"}


def test_no_database(client, monkeypatch, tmp_path):
    path = tmp_path / "missing.db"
    monkeypatch.setattr(api, "DB_PATH", path)
    assert client.get("/health").status_code == 503
    assert client.get("/metrics").status_code == 503
    assert not path.exists()


def test_docs_example(client):
    schema = client.get("/openapi.json").json()
    example = schema["components"]["schemas"]["Session"]["examples"][0]
    response = client.post("/predict", json=example)
    assert response.status_code == 200
    result = response.json()
    assert result["flag"] == int(result["probability"] >= result["threshold"])
    if result["model_version"] == "v1":
        assert result["probability"] == pytest.approx(0.3832031336)
