import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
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


def process_batch(path, events, model, threshold, reference):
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
        return row, report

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
        test_metrics = pd.read_csv(EVALUATION_DIR / "test_metrics_v1.csv", index_col="model_name")
        row["ap_drop"] = test_metrics.loc["HistGradientBoosting", "pr_auc"] - row["pr_auc"]
        row["actual_bot_share"] = y.mean()
        row["bot_share_gap"] = abs(y.mean() - flagged.mean())
    row["action"] = check_limits(row)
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


def main():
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


if __name__ == "__main__":
    main()
