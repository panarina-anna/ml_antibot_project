"""Проверки правил и смены версий без изменения рабочего реестра."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import api
from src import registry, retrain
from src.process_batch import check_limits


# Условные показатели нужны только для проверки граничных условий.
OLD = {"pr_auc": 0.70, "precision": 0.60, "recall": 0.71}
NEW = {"pr_auc": 0.72, "precision": 0.60, "recall": 0.70}


def test_rules():
    assert registry.can_replace(OLD, NEW)
    assert not registry.can_replace(OLD, {**NEW, "recall": 0.69999})
    assert not registry.can_replace(OLD, {**NEW, "precision": 0.59})
    assert not registry.can_replace(OLD, {**NEW, "pr_auc": 0.70})
    weak = {"pr_auc": 0.61, "precision": 0.48}
    assert not registry.can_replace(weak, {**NEW, "pr_auc": 0.64})
    assert not registry.can_replace(weak, {**NEW, "precision": 0.54})


def test_psi_alerts_without_labels():
    row = dict(duplicate_share=0, missing_platform_share=0, anomaly_share=0,
               predicted_bot_share=0.12, max_psi=0.10, has_labels=False)
    assert check_limits(row) == "Продолжить наблюдение"
    assert "Умеренный" in check_limits({**row, "max_psi": 0.11})
    assert "Существенный" in check_limits({**row, "max_psi": 0.26})


def test_missing_labels(tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame({"cookie_id": ["a", "b"], "target": [1, None]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="метки"):
        retrain.confirmed_data(path)


def test_no_previous_version(tmp_path):
    (tmp_path / "current.json").write_text(json.dumps({
        "active_version": "v1", "model_path": "models/model_v1.joblib"
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Предыдущей"):
        registry.rollback(tmp_path)


def test_switch_and_rollback(tmp_path, monkeypatch):
    # Две копии одной модели и условные метрики проверяют только работу реестра и API.
    model, info = registry.load_version("v1")
    registry.save_model(model, info, tmp_path)
    registry._switch("v1", None, tmp_path)
    rejected = {**info, "parent": "v1", "version": "v2",
                "active_metrics": OLD, "control_metrics": {**NEW, "recall": 0.69}}
    registry.save_model(model, rejected, tmp_path)
    with pytest.raises(ValueError, match="условия"):
        registry.activate("v2", tmp_path)
    assert registry.read_current(tmp_path)["active_version"] == "v1"

    accepted = {**rejected, "version": "v3", "control_metrics": NEW, "threshold": 0.5}
    registry.save_model(model, accepted, tmp_path)
    monkeypatch.setattr(api, "read_current", lambda: registry.read_current(tmp_path))
    monkeypatch.setattr(api, "load_version", lambda v: registry.load_version(v, tmp_path))
    api.cached_model.cache_clear()
    data = json.loads(api.example.read_text(encoding="utf-8"))
    with TestClient(api.app) as client:
        before = client.post("/predict", json=data).json()
        registry.activate("v3", tmp_path)
        after = client.post("/predict", json=data).json()
        assert before["model_version"] == "v1" and before["flag"] == 1
        assert after["model_version"] == "v3" and after["flag"] == 0
        registry.rollback(tmp_path)
        assert client.post("/predict", json=data).json() == before
    api.cached_model.cache_clear()


def test_confirmed_labels(tmp_path, monkeypatch):
    """Проверяем присоединение реальных меток на копии исторических данных."""
    from src.config import TRAIN_PATH
    from src.process_batch import update_batch

    db_path = tmp_path / "labels.db"
    monkeypatch.setattr(retrain, "DB_PATH", db_path)
    monkeypatch.setattr(retrain, "INCOMING_DIR", tmp_path)
    sessions = pd.read_csv(TRAIN_PATH, nrows=150)
    batch = tmp_path / "historical.csv"
    sessions.drop(columns="target").to_csv(batch, index=False)
    assert update_batch(batch, db_path) == "ok"

    labels = tmp_path / "labels.csv"
    sessions[["cookie_id", "target"]].iloc[::-1].to_csv(labels, index=False)
    result = retrain.confirmed_data(labels)
    expected = sessions.set_index("cookie_id").target
    assert result.target.sort_index().equals(expected.sort_index())
    with pytest.raises(ValueError, match="после исходного Test"):
        retrain.retrain(labels)
    sessions[["cookie_id", "target"]].iloc[1:].to_csv(labels, index=False)
    with pytest.raises(ValueError, match="охватывать"):
        retrain.confirmed_data(labels)
