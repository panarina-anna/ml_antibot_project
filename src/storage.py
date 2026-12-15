"""Хранилище признаков, прогнозов и истории обработки порций."""
import json
from numbers import Real

import pandas as pd

from src.features import ALL_FEATURES


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created TEXT DEFAULT CURRENT_TIMESTAMP,
    batch TEXT NOT NULL, status TEXT NOT NULL, n INTEGER,
    version TEXT, seconds REAL, message TEXT, sha TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS accepted_batch
    ON runs(batch) WHERE status = 'ok';
CREATE TABLE IF NOT EXISTS sessions_features (
    batch TEXT, cookie_id TEXT, features TEXT NOT NULL,
    PRIMARY KEY (batch, cookie_id)
);
CREATE TABLE IF NOT EXISTS predictions (
    batch TEXT, cookie_id TEXT, probability REAL, flag INTEGER, model_version TEXT,
    PRIMARY KEY (batch, cookie_id)
);
CREATE TABLE IF NOT EXISTS metrics_history (
    batch TEXT, metric TEXT, value REAL,
    PRIMARY KEY (batch, metric)
);
"""


def save_results(db, row, data, scores, threshold, version):
    """Сохраняем только признаки модели. Метка target в них не входит."""
    batch = row["batch"]
    features = data[ALL_FEATURES].astype(object)
    features = features.where(features.notna(), None).to_dict("records")
    db.executemany(
        "INSERT INTO sessions_features VALUES (?, ?, ?)",
        [(batch, key, json.dumps(values, allow_nan=False))
         for key, values in zip(data["cookie_id"], features)],
    )
    db.executemany(
        "INSERT INTO predictions VALUES (?, ?, ?, ?, ?)",
        [(batch, key, float(score), int(score >= threshold), version)
         for key, score in zip(data["cookie_id"], scores)],
    )
    metrics = [
        (batch, key, None if pd.isna(value) else float(value))
        for key, value in row.items() if isinstance(value, Real)
    ]
    db.executemany("INSERT INTO metrics_history VALUES (?, ?, ?)", metrics)


def history(db):
    """Одна строка на принятую порцию, в порядке загрузки."""
    runs = pd.read_sql_query(
        "SELECT run_id, created, batch, version, seconds, message "
        "FROM runs WHERE status = 'ok' ORDER BY run_id", db, index_col="batch"
    )
    metrics = pd.read_sql_query("SELECT * FROM metrics_history", db)
    if metrics.empty:
        return runs
    return runs.join(metrics.pivot(index="batch", columns="metric", values="value"))
