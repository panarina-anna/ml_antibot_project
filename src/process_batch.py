import argparse
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    DB_PATH,
    EVENTS_PATH,
    EVALUATION_DIR,
    INCOMING_DIR,
    MAX_ANOMALY_SHARE,
    MAX_BOT_SHARE_GAP,
    MAX_DUPLICATE_SHARE,
    MAX_MISSING_PLATFORM_SHARE,
    MAX_PREDICTED_BOT_SHARE,
    MAX_PR_AUC_DROP,
    MIN_PRECISION,
    MIN_PR_AUC,
    MIN_RECALL,
    NUM_BATCHES,
    PSI_CRITICAL,
    PSI_FEATURES,
    PSI_WARNING,
    REPORTS_DIR,
)
from src.evaluate import load_model, prepare_data
from src.features import ALL_FEATURES, prepare_dataset
from src.train import compute_metrics
from src.storage import SCHEMA, save_results
from src.registry import load_active_model


OUTPUT_DIR = REPORTS_DIR / "batches"


def distribution(values, cuts):
    """Доли по интервалам. Последняя группа предназначена для пропусков."""
    bins = np.searchsorted(cuts, values.dropna().to_numpy(), side="left")
    counts = np.bincount(bins, minlength=len(cuts) + 1)
    counts = np.append(counts, values.isna().sum()) + 0.5
    return counts / counts.sum()


def build_reference(train):
    """Границы и эталонные доли определяются только по Train."""
    reference = {}
    for feature in PSI_FEATURES:
        values = train[feature]
        cuts = np.unique(values.quantile(np.arange(1, 10) / 10).dropna())
        cuts = cuts[cuts < values.max()]
        reference[feature] = {
            "cuts": cuts.tolist(),
            "shares": distribution(values, cuts).tolist(),
        }
    return reference


def calculate_psi(data, reference):
    psi = {}
    for feature, ref in reference.items():
        expected = np.array(ref["shares"])
        actual = distribution(data[feature], ref["cuts"])
        psi[feature] = float(np.sum((actual - expected) * np.log(actual / expected)))
    return psi


def check_limits(row):
    alerts = []
    if row["duplicate_share"] > MAX_DUPLICATE_SHARE:
        alerts.append("Проверить дубликаты")
    if row["missing_platform_share"] > MAX_MISSING_PLATFORM_SHARE:
        alerts.append("Проверить заполнение платформы")
    if row["anomaly_share"] > MAX_ANOMALY_SHARE:
        alerts.append("Проверить аномалии")
    if row["predicted_bot_share"] > MAX_PREDICTED_BOT_SHARE:
        alerts.append("Проверить долю подозрительных сессий")
    if row["max_psi"] > PSI_CRITICAL:
        alerts.append("Существенный сдвиг — пересмотреть модель")
    elif row["max_psi"] > PSI_WARNING:
        alerts.append("Умеренный сдвиг — проверить следующую порцию")
    if row["has_labels"]:
        if row["pr_auc"] < MIN_PR_AUC or row["precision"] < MIN_PRECISION or row["recall"] < MIN_RECALL:
            alerts.append("Проверить качество модели")
        if row["ap_drop"] > MAX_PR_AUC_DROP or row["bot_share_gap"] > MAX_BOT_SHARE_GAP:
            alerts.append("Проверить разметку и состав трафика")
    return " | ".join(alerts) or "Продолжить наблюдение"


def calculate_batch(path, events, model, threshold, reference, baseline_ap=None):
    """Проверяем Q1–Q8 до расчёта прогнозов и PSI."""
    try:
        sessions = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        sessions = pd.DataFrame()  # Q1 отклонит порцию без обязательных столбцов.
    selected = events
    if "cookie_id" in sessions and "cookie_id" in events:
        selected = events[events["cookie_id"].isin(sessions["cookie_id"])]

    data, report = prepare_dataset(sessions, selected)
    row = {"batch": path.stem, "status": report["status"], "n_sessions": len(sessions)}
    if report["status"] != "ok":
        row["action"] = "Отклонить порцию"
        return row, report, data, None

    stats = report["stats"]
    scores = model.predict_proba(data[ALL_FEATURES])[:, 1]
    flagged = scores >= threshold
    psi = calculate_psi(data, reference)
    platform = selected["platform"].astype("string").str.strip()
    missing = platform.isna() | platform.eq("")
    before_dedup = stats["clean_events"] + stats["removed_duplicates"]

    row.update({
        "start": data["window_start_ts"].min().date(),
        "end": data["window_start_ts"].max().date(),
        "n_events": stats["clean_events"],
        "n_predicted_bots": int(flagged.sum()),
        "predicted_bot_share": flagged.mean(),
        "mean_score": scores.mean(),
        "predicted_bot_events": int(data.loc[flagged, "events_count"].sum()),
        "duplicate_share": stats["removed_duplicates"] / max(before_dedup, 1),
        "missing_platform_share": missing.mean() if len(selected) else np.nan,
        "anomaly_share": stats["anomaly_share"],
        "max_psi": max(psi.values()),
        "max_psi_feature": max(psi, key=psi.get),
        **{f"psi_{feature}": value for feature, value in psi.items()},
    })

    # В исходном test.csv нет target. Прогнозы не используем как разметку.
    row["has_labels"] = (
        "target" in data and data["target"].isin([0, 1]).all() and data["target"].nunique() == 2
    )
    if row["has_labels"]:
        y = data["target"].to_numpy(dtype=int)
        row.update(compute_metrics(y, scores, threshold))
        if not flagged.any():
            row["precision"] = np.nan
        if baseline_ap is None:
            test_metrics = pd.read_csv(EVALUATION_DIR / "test_metrics_v1.csv", index_col="model_name")
            baseline_ap = test_metrics.loc["HistGradientBoosting", "pr_auc"]
        row["ap_drop"] = baseline_ap - row["pr_auc"]
        row["actual_bot_share"] = y.mean()
        row["bot_share_gap"] = abs(y.mean() - flagged.mean())
    row["action"] = check_limits(row)
    return row, report, data, scores


def process_batch(path, events, model, threshold, reference):
    """Режим практики 4 без записи в базу."""
    row, report, _, _ = calculate_batch(path, events, model, threshold, reference)
    return row, report


def plot_monitoring(summary):
    """Показываем прогнозы, аномалии и сдвиг относительно Train."""
    valid = summary[summary["status"] == "ok"].set_index("batch")
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.5), layout="constrained")
    charts = [
        ("n_sessions", "Число сессий", "%.0f"),
        ("predicted_bot_events", "События в подозрительных сессиях", "%.0f"),
        ("predicted_bot_share", f"Подозрительные сессии, % • порог {MAX_PREDICTED_BOT_SHARE:.0%}", "%.2f"),
        ("mean_score", "Средняя оценка модели", "%.4f"),
        ("anomaly_share", f"События с аномалиями, % • порог {MAX_ANOMALY_SHARE:.0%}", "%.2f"),
    ]
    for ax, (col, title, fmt) in zip(axes.flat, charts):
        values = valid[col] * 100 if col.endswith("_share") else valid[col]
        bars = ax.bar(valid.index, values, color="#236991", width=0.6)
        ax.bar_label(bars, fmt=fmt, padding=3)
        ax.set_title(title)
        ax.margins(y=0.2)

    ax = axes[2, 1]
    for feature in PSI_FEATURES:
        ax.plot(valid.index, valid[f"psi_{feature}"], marker="o", label=feature)
    ax.set_title(f"PSI относительно Train • граница {PSI_WARNING:.2f}")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax.margins(y=0.12)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUTPUT_DIR / "monitoring_v1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_reports():
    paths = [INCOMING_DIR / f"batch_{i:02d}.csv" for i in range(1, NUM_BATCHES + 1)]
    if not all(path.exists() for path in paths):
        raise FileNotFoundError("Не хватает порций. Выполните python src/data_split.py")

    model, passport, _ = load_model()
    train, _, _, events = prepare_data(passport)
    reference = build_reference(train)
    rows, reports = [], {}
    for path in paths:
        row, report = process_batch(path, events, model, passport["threshold"], reference)
        rows.append(row)
        reports[path.stem] = report
        print(f"{path.stem} — {row['action']}")
        for message in report["errors"] + report["warnings"]:
            print("  ", message)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for filename, obj in [("psi_reference_v1.json", reference), ("quality_v1.json", reports)]:
        with (OUTPUT_DIR / filename).open("w", encoding="utf-8") as file:
            json.dump(obj, file, ensure_ascii=False, indent=2, allow_nan=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "batch_metrics_v1.csv", index=False, encoding="utf-8-sig")
    if summary["status"].eq("ok").any():
        if not summary["has_labels"].any():
            print("Полной разметки нет. Метрики качества по порциям не рассчитаны.")
        cols = ["batch", "status", "n_sessions", "n_predicted_bots", "predicted_bot_share", "max_psi"]
        print(summary[cols].round(4).to_string(index=False))
        plot_monitoring(summary)
    else:
        (OUTPUT_DIR / "monitoring_v1.png").unlink(missing_ok=True)
    print(f"Результаты сохранены в {OUTPUT_DIR}")


def update_batch(path, db_path=DB_PATH):
    """Обрабатываем одну порцию и записываем результат запуска в runs."""
    started = time.perf_counter()
    path = Path(path)
    batch = path.stem
    version = None
    digest = None
    n = 0

    with closing(sqlite3.connect(db_path, timeout=60)) as db, db:
        db.executescript(SCHEMA)
        db.execute("BEGIN IMMEDIATE")

        def finish(status, message):
            elapsed = time.perf_counter() - started
            db.execute(
                "INSERT INTO runs (batch, status, n, version, seconds, message, sha) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch, status, n, version, elapsed, message, digest),
            )
            print(f"{batch} — {status}, {elapsed:.2f} с. {message}")
            if status == "ok":
                count = db.execute("SELECT COUNT(*) FROM runs WHERE status='ok' AND version=?",
                                   (version,)).fetchone()[0]
                if count % NUM_BATCHES == 0:
                    print("Плановый пересмотр модели. Выполните python -m src.retrain")
            return status

        if not path.is_file():
            return finish("rejected", "Файл порции не найден.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        previous = db.execute(
            "SELECT sha, n, version FROM runs WHERE batch = ? AND status = 'ok'",
            (batch,),
        ).fetchone()
        if previous:
            if digest != previous[0]:
                return finish("rejected", "Под этим именем уже принята другая порция.")
            _, n, version = previous
            return finish("skipped", "Эта порция уже обработана.")

        try:
            model, passport = load_active_model()
            version = passport["version"]
            if version == "v1":
                reference_path = OUTPUT_DIR / "psi_reference_v1.json"
                reference = json.loads(reference_path.read_text(encoding="utf-8"))
                baseline_ap = None
            else:
                reference = passport["psi_reference"]
                baseline_ap = passport["control_metrics"]["pr_auc"]
            if set(reference) != set(PSI_FEATURES):
                raise ValueError("Состав признаков PSI не совпадает с конфигурацией.")
            events = pd.read_csv(EVENTS_PATH)
            threshold = passport["threshold"]
            row, report, data, scores = calculate_batch(
                path, events, model, threshold, reference, baseline_ap
            )
        except (OSError, ValueError, KeyError) as error:
            return finish("rejected", str(error))

        n = row["n_sessions"]
        if row["status"] != "ok":
            return finish("rejected", " | ".join(report["errors"]))

        save_results(db, row, data, scores, threshold, version)
        print(f"Сессий {n}, подозрительных {row['n_predicted_bots']}, "
              f"максимальный PSI {row['max_psi']:.4f}")
        return finish("ok", " | ".join([row["action"]] + report["warnings"]))


def main():
    parser = argparse.ArgumentParser(description="Анализ порций сессий")
    parser.add_argument("file", nargs="?", type=Path, help="Путь к одной CSV-порции")
    args = parser.parse_args()
    if args.file is None:
        run_reports()
    elif update_batch(args.file) == "rejected":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
