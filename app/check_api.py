"""Проверка API на первых 200 сессиях последней принятой порции."""
import csv
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from math import ceil
from statistics import mean, median
from time import perf_counter

import httpx2

from src.config import DB_PATH, REPORTS_DIR


LIMIT_MS = 200


def save_timings(rows):
    folder = REPORTS_DIR / "api"
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("timings_%Y%m%d_%H%M%S_%f.csv")
    path = folder / name
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["request_no", "batch", "model_version", "http_status",
                         "response_ms", "over_200_ms", "matches_batch", "predict_ms"])
        writer.writerows(rows)
    return path


def main():
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT batch, cookie_id, features, probability, flag, model_version
            FROM sessions_features JOIN predictions USING (batch, cookie_id)
            WHERE batch = (SELECT batch FROM runs WHERE status = 'ok'
                           ORDER BY run_id DESC LIMIT 1)
            ORDER BY cookie_id LIMIT 200
        """).fetchall()
    if not rows:
        raise SystemExit("Сначала обработайте порцию данных.")

    timings, results, slow = [], [], []
    matches = 0
    with httpx2.Client(base_url="http://127.0.0.1:8000", trust_env=False) as client:
        health = client.get("/health")
        health.raise_for_status()
        metrics = client.get("/metrics")
        metrics.raise_for_status()
        version = health.json()["model_version"]
        latest = metrics.json()
        if (latest["batch"], latest["model_version"]) != (rows[0][0], rows[0][5]):
            raise SystemExit("У сервера и текущего проекта разные последние порции или версии.")
        if version != rows[0][5]:
            raise SystemExit("Последняя порция рассчитана другой версией. Сравнение пропущено.")
        print(f"Модель {version}, порция {latest['batch']}, сессий {latest['n_sessions']}.")

        # Учитываем все запросы /predict, включая первый. CSV запишем после замера.
        for number, (batch, key, raw, score, flag, saved_version) in enumerate(rows, 1):
            data = {"cookie_id": key, **json.loads(raw)}
            start = perf_counter()
            response = client.post("/predict", json=data)
            elapsed = (perf_counter() - start) * 1000
            response.raise_for_status()
            result = response.json()
            same = (result["model_version"] == saved_version and result["flag"] == flag
                    and result["cookie_id"] == key and abs(result["probability"] - score) < 1e-10)
            matches += int(same)
            timings.append(elapsed)
            predict_ms = response.headers.get("X-Predict-Ms", "")
            if elapsed > LIMIT_MS:
                slow.append((number, elapsed, predict_ms))
            results.append([number, batch, saved_version, response.status_code,
                            elapsed, int(elapsed > LIMIT_MS), int(same), predict_ms])

    path = save_timings(results)
    peak = max(timings)
    p95 = sorted(timings)[ceil(0.95 * len(timings)) - 1]
    print(f"Совпали с пакетным расчётом {matches} из {len(rows)} прогнозов.")
    print(f"Первый запрос {timings[0]:.2f} мс. Максимум {peak:.2f} мс, запрос №{timings.index(peak)+1}.")
    print(f"Среднее {mean(timings):.2f} мс, медиана {median(timings):.2f} мс, P95 {p95:.2f} мс.")
    print(f"Ответов дольше {LIMIT_MS} мс — {len(slow)}.")
    if not results[0][-1]:
        print("Нет данных X-Predict-Ms. Проверьте, перезапущен ли обновлённый сервер.")
    for number, elapsed, inside in slow:
        print(f"№{number} — всего {elapsed:.2f} мс, внутри обработчика {inside or 'нет данных'} мс.")
    print("Замеры сохранены в", path)
    if matches != len(rows):
        raise SystemExit("Проверьте версию модели и состав признаков.")


if __name__ == "__main__":
    main()
