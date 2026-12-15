"""Плановый пересмотр, обучение по подтверждённым меткам и безопасная демонстрация."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import sklearn
from sklearn.base import clone

from src.config import DB_PATH, INCOMING_DIR, MIN_RECALL, MODELS_DIR, NUM_BATCHES
from src.evaluate import prepare_data
from src.features import ALL_FEATURES, NUMERIC_FEATURES
from src.process_batch import build_reference
from src.registry import (
    _switch, activate, can_replace, load_active_model, load_version, rollback, save_model,
)
from src.storage import history
from src.train import compute_metrics, data_info, file_md5, select_threshold, split_by_date


def review():
    _, info = load_active_model()
    print("Активная модель", info["version"])
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
        data = history(db)
    data = data[data.version == info["version"]]
    if data.empty:
        print("Для этой версии ещё нет принятых порций.")
        return
    print(data[["n_sessions", "predicted_bot_share", "max_psi", "message"]].round(4).to_string())
    print(f"Принято порций — {len(data)}. Полная разметка есть у {int(data.has_labels.sum())}.")
    if len(data) >= NUM_BATCHES:
        print("Наступил срок планового пересмотра.")
    if data.message.ne("Продолжить наблюдение").any():
        print("Проверьте предупреждения и источник данных до переобучения.")
    if not data.has_labels.all():
        print("Для переобучения нужны подтверждённые метки. Прогнозы не используем.")
    print("Текущая версия сохранена.")


def confirmed_data(labels_path):
    """Связываем фактические метки с признаками принятых сессий по cookie_id."""
    labels = pd.read_csv(labels_path, dtype={"cookie_id": str})
    if set(labels.columns) != {"cookie_id", "target"} or labels.cookie_id.duplicated().any():
        raise ValueError("Нужны только cookie_id и target, по одной строке на сессию.")
    if labels.cookie_id.isna().any() or not labels.target.isin([0, 1]).all():
        raise ValueError("Проверьте идентификаторы и метки 0 или 1.")

    frames = []
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
        runs = db.execute("SELECT batch, sha FROM runs WHERE status='ok' ORDER BY run_id")
        for batch, digest in runs:
            path = INCOMING_DIR / f"{batch}.csv"
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Файл {batch} изменился после загрузки.")
            sessions = pd.read_csv(path, parse_dates=["window_start_ts"]).set_index("cookie_id")
            rows = db.execute("SELECT cookie_id, features FROM sessions_features WHERE batch=?",
                              (batch,))
            part = pd.DataFrame.from_dict({k: json.loads(v) for k, v in rows}, orient="index")
            if set(part.index) != set(sessions.index):
                raise ValueError(f"Для {batch} сохранены не все признаки.")
            part["window_start_ts"] = sessions.window_start_ts
            if "target" in sessions:
                part["known_target"] = sessions.target
            frames.append(part)
    if not frames:
        raise ValueError("Нет принятых порций.")
    data = pd.concat(frames, verify_integrity=True)
    if set(labels.cookie_id) != set(data.index):
        raise ValueError("Разметка должна охватывать все принятые сессии без лишних строк.")
    data["target"] = labels.set_index("cookie_id").target.astype(int)
    if "known_target" in data and (data.known_target.notna() & data.known_target.ne(data.target)).any():
        raise ValueError("Метки расходятся с исходной порцией.")
    return data.astype(dict.fromkeys(NUMERIC_FEATURES, float))


def fit_candidate(base, train, validation):
    """Переобучаем тот же пайплайн. Порог выбираем только на валидации."""
    model = clone(base).fit(train[ALL_FEATURES], train.target)
    scores = model.predict_proba(validation[ALL_FEATURES])[:, 1]
    threshold = select_threshold(validation.target.to_numpy(), scores, MIN_RECALL)
    return model, threshold


def evaluate(model, threshold, control):
    scores = model.predict_proba(control[ALL_FEATURES])[:, 1]
    return compute_metrics(control.target.to_numpy(), scores, threshold)


def compare(base, current, train, validation, control, folder, source):
    for part in (train, validation, control):
        if set(part.target.unique()) != {0, 1}:
            raise ValueError("В каждом периоде нужны подтверждённые метки обоих классов.")
    if not (train.window_start_ts.max() < validation.window_start_ts.min()
            and validation.window_start_ts.max() < control.window_start_ts.min()):
        raise ValueError("Периоды обучения, настройки и контроля пересекаются.")

    candidate, threshold = fit_candidate(base, train, validation)
    old = evaluate(base, current["threshold"], control)
    new = evaluate(candidate, threshold, control)
    versions = [int(p.stem[7:]) for p in folder.glob("model_v*.json") if p.stem[7:].isdigit()]
    version = f"v{max(versions) + 1}"
    info = {
        "version": version, "parent": current["version"], "model_name": "HistGradientBoosting",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "features": ALL_FEATURES, "threshold": threshold,
        "train": data_info(train), "validation": data_info(validation), "control": data_info(control),
        "active_metrics": old, "control_metrics": new, "can_replace": can_replace(old, new),
        "source": source, "psi_reference": build_reference(train),
    }
    save_model(candidate, info, folder)
    print("Обучение, настройка порога, контроль:", len(train), len(validation), len(control))
    print(pd.DataFrame([old, new], index=[current["version"], version]).round(4).to_string())
    print(f"Порог кандидата {threshold:.8f}.")
    print("Замена разрешена." if info["can_replace"] else "Условия замены не выполнены.")
    return info


def retrain(labels_path):
    data = confirmed_data(labels_path)
    base, current = load_active_model()
    _, original = load_version("v1")
    if data.window_start_ts.dt.normalize().min() <= pd.Timestamp(original["test"]["end"]):
        raise ValueError("Новые порции должны идти после исходного Test.")
    # Ранее использованные периоды можно добавить только в обучение.
    cutoff = current.get("control", original["test"])["end"]
    fresh = data.window_start_ts.dt.normalize() > pd.Timestamp(cutoff)
    if data.loc[fresh, "window_start_ts"].dt.normalize().nunique() < 3:
        raise ValueError("Недостаточно новых дней для обучения, настройки и контроля.")
    train, validation, control = split_by_date(data[fresh])
    initial, val, _, _ = prepare_data(original)
    train = pd.concat([initial, val, data[~fresh], train], ignore_index=True)
    source = {"labels_md5": file_md5(labels_path), "original_md5": original["data_md5"]}
    info = compare(base, current, train, validation, control, MODELS_DIR, source)
    print("Сохранён кандидат", info["version"], "без изменения действующей версии.")
    if info["can_replace"]:
        print("Для подтверждения выполните python -m src.retrain --activate", info["version"])


def demo():
    """Два заново обученных экземпляра. Все изменения указателя происходят во временной папке."""
    base, original = load_version("v1")
    train, validation, _, _ = prepare_data(original)
    early = train[train.window_start_ts < "2026-04-10"]
    tune = validation[validation.window_start_ts < "2026-04-15"]
    control = validation[validation.window_start_ts >= "2026-04-15"]
    print("Учебный пример. Обе модели обучаются заново, исходная v1 не участвует в сравнении.")
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        first, threshold = fit_candidate(base, early, tune)
        current = {"version": "v1", "features": ALL_FEATURES, "threshold": threshold,
                   "sklearn_version": sklearn.__version__}
        save_model(first, current, folder)
        _switch("v1", None, folder)
        print(f"Первая учебная модель обучена на {len(early)} сессиях.")
        info = compare(first, current, train, tune, control, folder, "historical_demo")
        if info["can_replace"]:
            activate("v2", folder)
        else:
            print("Учебный кандидат отклонён. Отдельно проверяем только механизм смены файлов.")
            _switch("v2", "v1", folder)
        second, meta = load_active_model(folder)
        print("Временная версия", meta["version"])
        assert evaluate(second, meta["threshold"], control) == info["control_metrics"]
        rollback(folder)
        restored, meta = load_active_model(folder)
        assert meta["version"] == "v1"
        assert evaluate(restored, meta["threshold"], control) == info["active_metrics"]
        print("После отката результаты первой учебной модели совпали.")
    print("Рабочий каталог models не изменён.")


def main():
    parser = argparse.ArgumentParser(description="Пересмотр модели и управление версиями")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--demo", action="store_true", help="Проверка на истории во временной папке")
    actions.add_argument("--labels", type=Path, help="CSV с подтверждёнными cookie_id и target")
    actions.add_argument("--activate", help="Версия кандидата, прошедшего проверку")
    actions.add_argument("--rollback", action="store_true", help="Вернуть предыдущую версию")
    args = parser.parse_args()
    try:
        if args.demo:
            demo()
        elif args.labels:
            retrain(args.labels)
        elif args.activate:
            activate(args.activate)
        elif args.rollback:
            rollback()
        else:
            review()
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
