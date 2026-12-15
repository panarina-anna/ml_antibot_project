import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    CONFIDENCE_LEVEL,
    COST_FN,
    COST_FP,
    EVALUATION_DIR,
    EVALUATION_FIGURES_DIR,
    EVENTS_PATH,
    MAX_BOT_SHARE_GAP,
    MAX_PR_AUC_DROP,
    MIN_PR_AUC,
    MIN_PR_AUC_GAIN,
    MIN_PRECISION,
    MIN_RECALL,
    MODELS_DIR,
    N_BOOTSTRAP,
    PSI_CRITICAL,
    PSI_FEATURES,
    PSI_WARNING,
    RANDOM_STATE,
    REPORTS_DIR,
    TRAIN_PATH,
)
from src.features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_dataset
from src.train import (
    compute_metrics,
    data_info,
    file_md5,
    make_preprocessor,
    select_threshold,
    split_by_date,
)


def load_model():
    """Загружаем зафиксированную в главе 3 версию и результаты того же запуска."""
    with (MODELS_DIR / "model_v1.json").open(encoding="utf-8") as file:
        passport = json.load(file)

    if passport["version"] != "v1" or passport["model_name"] != "HistGradientBoosting":
        raise ValueError("Для оценки нужна модель HistGradientBoosting версии v1.")
    if sklearn.__version__ != passport["sklearn_version"]:
        raise ValueError(
            f"Для v1 нужна scikit-learn {passport['sklearn_version']}, "
            f"установлена {sklearn.__version__}."
        )
    if passport["features"] != ALL_FEATURES:
        raise ValueError("Состав или порядок признаков отличается от версии v1.")

    results = pd.read_csv(REPORTS_DIR / passport["experiments_file"], index_col="model_name")
    same_version = results["version"].eq(passport["version"]).all()
    same_run = results["created_at"].eq(passport["created_at"]).all()
    if not same_version or not same_run:
        raise ValueError("Таблица экспериментов и паспорт относятся к разным запускам.")

    model = joblib.load(MODELS_DIR / "model_v1.joblib")
    return model, passport, results


def prepare_data(passport):
    """Повторяем разбиение из train.py. Признаки Test пока не рассчитываем."""
    for path in (TRAIN_PATH, EVENTS_PATH):
        if file_md5(path) != passport["data_md5"][path.name]:
            raise ValueError(f"Файл {path.name} отличается от использованного для v1.")

    sessions = pd.read_csv(TRAIN_PATH, parse_dates=["window_start_ts"])
    if sessions["cookie_id"].duplicated().any():
        raise ValueError("В train.csv есть повторяющиеся cookie_id.")

    train, val, test = split_by_date(sessions)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        if data_info(part) != passport[name]:
            raise ValueError(f"Разбиение {name} не совпадает с паспортом v1.")
        print(f"{name.capitalize()}: {len(part)} сессий")

    events = pd.read_csv(EVENTS_PATH)
    history = build_dataset(pd.concat([train, val]), events)
    return history.loc[train["cookie_id"]], history.loc[val["cookie_id"]], test, events


def build_dataset(sessions, events):
    """Проверяем данные и сохраняем порядок сессий при расчёте признаков."""
    selected = events[events["cookie_id"].isin(sessions["cookie_id"])]
    dataset, report = prepare_dataset(sessions, selected)
    if report["status"] != "ok":
        raise ValueError(f"Ошибка проверки данных: {report['errors']}")
    return dataset.set_index("cookie_id").loc[sessions["cookie_id"]]


def restore_forest(train, passport, params):
    """Обучаем только случайный лес с уже выбранными параметрами."""
    forest = Pipeline([
        ("prep", make_preprocessor(scale_numeric=False)),
        ("model", RandomForestClassifier(random_state=passport["random_state"], n_jobs=-1)),
    ])
    forest.set_params(**params)
    forest.fit(train[ALL_FEATURES], train["target"].astype(int))
    return forest


def predict_scores(model, forest, weights, X, train_bot_share):
    """Ансамбль усредняет вероятности бустинга и леса с весами из отчёта."""
    hgb = model.predict_proba(X)[:, 1]
    rf = forest.predict_proba(X)[:, 1]
    return {
        "DummyBaseline": np.full(len(X), train_bot_share),
        "HistGradientBoosting": hgb,
        "SoftVotingEnsemble": np.average([hgb, rf], axis=0, weights=weights),
    }


def check_validation(y_val, scores, passport, results):
    """Сверяем метрики с точностью, с которой их сохранил train.py."""
    thresholds = {
        "DummyBaseline": 0.5,
        "HistGradientBoosting": passport["threshold"],
        "SoftVotingEnsemble": select_threshold(
            y_val, scores["SoftVotingEnsemble"], passport["min_recall_target"]
        ),
    }
    print("\nValidation")
    for name, proba in scores.items():
        threshold = thresholds[name]
        metrics = compute_metrics(y_val, proba, threshold)
        row = results.loc[name]
        print(f"{name:22s} PR-AUC = {metrics['pr_auc']:.4f}  порог = {threshold:.8f}")

        for key, value in metrics.items():
            expected = row[f"val_{key}"]
            if round(value, 4) != expected:
                raise ValueError(
                    f"{name}: {key} = {value:.4f}, в отчёте v1 — {expected:.4f}."
                )
        if round(threshold, 4) != row["threshold"]:
            raise ValueError(f"{name}: порог не совпал с отчётом v1.")

    return thresholds


def evaluate_models(y, scores, thresholds):
    """Считаем метрики при фиксированных порогах для одной и той же выборки."""
    metrics = {}
    for name, proba in scores.items():
        metrics[name] = compute_metrics(y, proba, thresholds[name])
        # Без положительных прогнозов знаменатель Precision равен нулю.
        if not (proba >= thresholds[name]).any():
            metrics[name]["precision"] = np.nan
    return metrics


def paired_bootstrap(y, scores, thresholds, metrics):
    """В каждом повторе все три модели оцениваются на одинаковых сессиях."""
    rng = np.random.default_rng(RANDOM_STATE)
    samples = {name: [] for name in scores}
    for i in range(1, N_BOOTSTRAP + 1):
        idx = rng.integers(0, len(y), size=len(y))
        sample_scores = {name: proba[idx] for name, proba in scores.items()}
        sample_metrics = evaluate_models(y[idx], sample_scores, thresholds)
        for name in scores:
            samples[name].append(sample_metrics[name])
        if i % 250 == 0:
            print(f"Готово {i} из {N_BOOTSTRAP}")

    # Сначала вычитаем AP в каждой паре, затем находим границы интервала.
    alpha = (1 - CONFIDENCE_LEVEL) / 2
    intervals = []
    for name, rows in samples.items():
        table = pd.DataFrame(rows)
        for metric in table:
            low, high = table[metric].quantile([alpha, 1 - alpha])
            intervals.append([name, metric, metrics[name][metric], low, high])

    hgb = "HistGradientBoosting"
    ensemble = "SoftVotingEnsemble"
    diff = pd.DataFrame(samples[hgb])["pr_auc"] - pd.DataFrame(samples[ensemble])["pr_auc"]
    low, high = diff.quantile([alpha, 1 - alpha])
    delta = metrics[hgb]["pr_auc"] - metrics[ensemble]["pr_auc"]
    intervals.append([f"{hgb} - {ensemble}", "pr_auc", delta, low, high])

    print(f"Разность AP бустинга и ансамбля: {delta:+.4f}")
    print(f"{CONFIDENCE_LEVEL:.0%} доверительный интервал: [{low:+.4f}, {high:+.4f}]")
    if low > 0:
        print("Преимущество бустинга статистически значимо.")
    elif high < 0:
        print("Преимущество ансамбля статистически значимо.")
    else:
        print("Статистически значимого различия не выявлено.")

    return pd.DataFrame(intervals, columns=["model_name", "metric", "value", "ci_low", "ci_high"])


def check_acceptance(metrics):
    """Проверяем четыре условия протокола по неокруглённым значениям v1."""
    model = metrics["HistGradientBoosting"]
    gain = model["pr_auc"] - metrics["DummyBaseline"]["pr_auc"]
    checks = pd.DataFrame([
        ["pr_auc", model["pr_auc"], MIN_PR_AUC],
        ["precision", model["precision"], MIN_PRECISION],
        ["recall", model["recall"], MIN_RECALL],
        ["pr_auc_gain", gain, MIN_PR_AUC_GAIN],
    ], columns=["metric", "value", "minimum"])
    checks["passed"] = checks["value"] >= checks["minimum"]
    return checks


def select_cost_threshold(y_val, proba):
    """Ищем минимум потерь на Validation среди порогов с допустимой полнотой."""
    n_bots = y_val.sum()
    if n_bots == 0:
        raise ValueError("Для выбора порога нужны боты на Validation.")
    rows = []
    for threshold in np.unique(proba):
        predicted = proba >= threshold
        fp = np.sum(predicted & (y_val == 0))
        fn = np.sum(~predicted & (y_val == 1))
        recall = (n_bots - fn) / n_bots
        rows.append([threshold, recall, COST_FP * fp + COST_FN * fn])

    curve = pd.DataFrame(rows, columns=["threshold", "recall", "cost"])
    valid = curve[curve["recall"] >= MIN_RECALL]
    # При равных потерях выбираем больший порог.
    best = valid.loc[valid["cost"] == valid["cost"].min(), "threshold"].max()
    return best, curve


def compare_thresholds(split, y, proba, variants):
    """Для каждого правила считаем матрицу ошибок и суммарные потери."""
    rows = []
    for name, threshold in variants.items():
        pred = proba >= threshold
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        metrics = compute_metrics(y, proba, threshold)
        rows.append({
            "split": split, "variant": name, "threshold": threshold,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": metrics["precision"] if pred.any() else np.nan,
            "recall": metrics["recall"], "f1": metrics["f1"],
            "cost": COST_FP * fp + COST_FN * fn,
        })
    return pd.DataFrame(rows)


def save_figure(fig, filename):
    fig.savefig(EVALUATION_FIGURES_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cost(curve, val_table):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    limit = curve.loc[curve["recall"] >= MIN_RECALL, "threshold"].max()
    ax.axvspan(0, limit, color="#dcefe9", label=f"Полнота ≥ {MIN_RECALL:.2f}")
    ax.step(curve["threshold"], curve["cost"], where="pre", color="#236991", lw=1.8)
    for name, color in [("standard", "#ac521c"), ("cost", "#11745e")]:
        row = val_table.loc[val_table["variant"] == name].iloc[0]
        label = "Стандартный" if name == "standard" else "По цене ошибок"
        ax.scatter(row.threshold, row.cost, s=65, color=color, zorder=3)
        ax.annotate(f"{label} • {row.threshold:.6g}\nПотери — {row.cost}",
                    (row.threshold, row.cost), xytext=(12, 14),
                    textcoords="offset points", color=color, fontsize=11)
    # При порогах около нуля потери в десятки раз больше, чем при рабочем.
    ax.set_yscale("log")
    ticks = [80, 120, 200, 400, 800, 1600, 3200]
    ax.set_yticks(ticks, labels=ticks)
    ax.minorticks_off()
    ax.set(xlim=(0, 1), xlabel="Порог вероятности", ylabel="Потери, усл. ед. • лог. шкала",
           title="Стоимость ошибок на валидационной выборке")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    save_figure(fig, "threshold_cost_v1.png")


def plot_curves(y, proba, metrics, test_table):
    fpr, tpr, _ = roc_curve(y, proba)
    precision, recall, _ = precision_recall_curve(y, proba)
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    roc.plot(fpr, tpr, color="#236991", lw=2)
    roc.plot([0, 1], [0, 1], "--", color="gray")
    roc.set(title=f"ROC-кривая на Test • AUC = {metrics['roc_auc']:.4f}",
            xlabel="Доля ложных срабатываний", ylabel="Полнота")
    pr.step(recall, precision, where="post", color="#236991", lw=2)
    pr.axhline(y.mean(), ls="--", color="gray", label=f"Доля ботов — {y.mean():.2%}")
    pr.set(title=f"PR-кривая на Test • AP = {metrics['pr_auc']:.4f}",
           xlabel="Полнота", ylabel="Точность")
    colors = {"standard": "#ac521c", "working": "#11745e", "cost": "#80529e"}
    for row in test_table.drop_duplicates("threshold").itertuples():
        label = f"Порог {row.threshold:.6g}"
        style = dict(s=75, color=colors[row.variant], edgecolors="white", label=label, zorder=3)
        roc.scatter(row.fp / (row.fp + row.tn), row.recall, **style)
        pr.scatter(row.recall, row.precision, **style)
    for ax in (roc, pr):
        ax.set(xlim=(-0.015, 1.015), ylim=(-0.015, 1.035))
        ax.grid(alpha=0.22)
    roc.legend(loc="lower right")
    pr.legend(loc="lower left", bbox_to_anchor=(0, 0.11))
    save_figure(fig, "roc_pr_v1.png")


def plot_matrices(test_table):
    # Если два правила дали одинаковый порог, показываем общую матрицу.
    names = {"standard": "Стандартный", "working": "Рабочий v1", "cost": "По цене ошибок"}
    groups = test_table.groupby("threshold", sort=False)
    fig, axes = plt.subplots(1, len(groups), figsize=(4.8 * len(groups), 4.1),
                             layout="constrained")
    for ax, (threshold, group) in zip(np.atleast_1d(axes), groups):
        row = group.iloc[0]
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        title = " / ".join(names[key] for key in group["variant"])
        ax.set_title(f"{title}\nПорог {threshold:.6g} • Потери {row.cost}", pad=10)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum())
        for (i, j), value in np.ndenumerate(matrix):
            color = "white" if value > matrix.sum() / 2 else "#173854"
            ax.text(j, i, str(value), ha="center", va="center", fontsize=17, color=color)
        ax.set_xticks([0, 1], ["Люди", "Боты"])
        ax.set_yticks([0, 1], ["Люди", "Боты"])
        ax.set(xlabel="Прогноз модели", ylabel="Фактический класс")
    save_figure(fig, "confusion_matrices_v1.png")


def evaluate_slices(test, proba, threshold):
    """Сравниваем группы Test при одном рабочем пороге модели v1."""
    data = test[["target", "primary_platform", "events_count"]].copy()
    data["score"] = proba
    data["activity"] = pd.cut(
        data["events_count"], bins=[-1, 5, 20, np.inf], labels=["0–5", "6–20", "21+"]
    )

    rows = []
    for column in ["primary_platform", "activity"]:
        for group, part in data.groupby(column, observed=True):
            y = part["target"]
            pred = part["score"] >= threshold
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            n_bots = tp + fn

            # При отсутствии одного из классов не оцениваем ранжирование.
            ap = np.nan
            if y.nunique() == 2:
                ap = average_precision_score(y, part["score"])

            rows.append({
                "slice": column, "group": group,
                "n_sessions": len(part), "n_bots": n_bots,
                "bot_share": n_bots / len(part),
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                "pr_auc": ap,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / n_bots if n_bots else np.nan,
            })
    return pd.DataFrame(rows)


def plot_slices(slices):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    titles = ["Основная платформа", "Число событий в сессии"]
    labels = {"android": "Android", "ios": "iOS", "web": "Web"}
    for ax, column, title in zip(axes, ["primary_platform", "activity"], titles):
        part = slices[slices["slice"] == column]
        x = np.arange(len(part))
        precision = ax.bar(x - 0.18, part["precision"], 0.36, color="#236991", label="Точность")
        recall = ax.bar(x + 0.18, part["recall"], 0.36, color="#c66820", label="Полнота")
        for bars in (precision, recall):
            ax.bar_label(bars, fmt="%.3f", padding=3)
        ticks = [f"{labels.get(r.group, r.group)}\nБотов: {r.n_bots}" for r in part.itertuples()]
        ax.set_xticks(x, ticks)
        ax.set(title=title, ylim=(0, 1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save_figure(fig, "slices_v1.png")


def feature_importance(model, val, test):
    """Сравниваем снижение AP на Validation и Test при пяти перемешиваниях."""
    result = pd.DataFrame({"feature": ALL_FEATURES})
    for split, data in [("val", val), ("test", test)]:
        perm = permutation_importance(
            model, data[ALL_FEATURES], data["target"].to_numpy(),
            scoring="average_precision", n_repeats=5, random_state=RANDOM_STATE,
        )
        result[f"{split}_drop"] = perm.importances_mean
        result[f"{split}_std"] = perm.importances_std

    result = result.sort_values("test_drop", ascending=False)
    top = result.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    y = np.arange(len(top))
    ax.barh(y + 0.18, top["val_drop"], 0.36, label="Validation", color="#91b8d5")
    ax.barh(y - 0.18, top["test_drop"], 0.36, label="Test", color="#236991")
    ax.set_yticks(y, top["feature"])
    ax.set(title="Десять наиболее важных признаков на Test",
           xlabel="Среднее снижение PR-AUC при перемешивании признака")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right")
    save_figure(fig, "permutation_importance_v1.png")
    return result


def partial_dependence(model, test, importance):
    """Поочерёдно фиксируем признак и усредняем оценки модели по сессиям."""
    numeric = importance[importance["feature"].isin(NUMERIC_FEATURES)]
    features = numeric["feature"].head(3)
    labels = {
        "dt_q75": "Верхний квартиль пауз, с",
        "dt_median": "Медианная пауза, с",
        "edge_ptr_share": "Доля точек у границы экрана",
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    rows = []
    for ax, feature in zip(axes, features):
        # Учитываем только сессии, в которых признак определён.
        X = test.loc[test[feature].notna(), ALL_FEATURES].copy()
        low, high = X[feature].quantile([0.01, 0.99])
        if feature in ("dt_q75", "dt_median") and low > 0:
            grid = np.geomspace(low, high, 40)
            ax.set_xscale("log")
        else:
            grid = np.linspace(low, high, 40)

        means = []
        for value in grid:
            X[feature] = value
            score = model.predict_proba(X)[:, 1].mean()
            means.append(score)
            rows.append([feature, len(X), value, score])

        ax.plot(grid, means, color="#236991", marker="o", markersize=3)
        ax.set(title=f"{feature} • {len(X)} сессий", xlabel=labels.get(feature, feature))
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Средняя оценка вероятности бота")
    save_figure(fig, "pdp_v1.png")
    return pd.DataFrame(rows, columns=["feature", "n_sessions", "value", "mean_score"])


def explain_predictions(model, train, test, scores, threshold):
    """Заменяем по одному признаку на типичное значение из Train."""
    typical = train[NUMERIC_FEATURES].median().to_dict()
    typical.update(train[CATEGORICAL_FEATURES].mode().iloc[0].to_dict())
    y = test["target"].to_numpy()
    pred = scores >= threshold
    cases = {
        "TP": (y == 1) & pred,
        "FP": (y == 0) & pred,
        "FN": (y == 1) & ~pred,
    }
    rows = []
    for case, mask in cases.items():
        # Выбираем середину группы по оценке модели. При чётном числе берём нижнюю медиану.
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        ordered = indices[np.argsort(scores[indices], kind="stable")]
        i = ordered[(len(ordered) - 1) // 2]

        # В каждой копии сессии меняется только один признак.
        copies = test.iloc[[i] * len(ALL_FEATURES)][ALL_FEATURES].reset_index(drop=True)
        for j, feature in enumerate(ALL_FEATURES):
            copies.loc[j, feature] = typical[feature]
        new_scores = model.predict_proba(copies)[:, 1]

        for feature, new_score in zip(ALL_FEATURES, new_scores):
            rows.append({
                "case": case, "test_row": i + 1, "target": y[i], "prediction": int(pred[i]),
                "score": scores[i], "feature": feature, "original": test.iloc[i][feature],
                "train_value": typical[feature], "new_score": new_score,
                "delta": scores[i] - new_score,
            })

    explanations = pd.DataFrame(rows)
    return explanations.sort_values("delta", key=abs, ascending=False)


def check_robustness(model, test, threshold):
    """Проверяем два искажения на отдельных копиях Test без изменения порога."""
    X = test[ALL_FEATURES]
    y = test["target"].to_numpy()
    cols = ["dt_median", "dt_q75"]
    rng = np.random.default_rng(RANDOM_STATE)

    # В пределах сессии обе паузы меняются в одинаковой пропорции.
    noisy = X.copy()
    factors = rng.uniform(0.9, 1.1, size=len(X))
    noisy[cols] = X[cols].mul(factors, axis=0)

    # Скрываем оба значения у 20 % всех сессий, исключив исходные пропуски.
    missing = X.copy()
    available = X[cols].dropna().index
    selected = rng.choice(available, size=round(0.2 * len(X)), replace=False)
    missing.loc[selected, cols] = np.nan

    rows = []
    for scenario, data in [("original", X), ("noise", noisy), ("missing", missing)]:
        scores = model.predict_proba(data)[:, 1]
        metrics = compute_metrics(y, scores, threshold)
        tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
        rows.append({
            "scenario": scenario, "n_sessions": len(data),
            "n_missing": data[cols].isna().any(axis=1).sum(),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, **metrics,
        })

    result = pd.DataFrame(rows)
    for metric in ["pr_auc", "precision", "recall"]:
        result[f"delta_{metric}"] = result[metric] - result.loc[0, metric]
    return result


def save_model_card(passport, intervals, checks, slices, importance, robustness):
    """Сохраняем паспорт оценки отдельно от файла с параметрами обучения."""
    name = passport["model_name"]
    scores = intervals[intervals["model_name"] == name]
    base, noise, missing = list(robustness.itertuples(index=False))
    n_bots = base.tp + base.fn
    decision = "Вернуть модель на доработку."
    if checks["passed"].all():
        decision = "Допустить модель к отбору сессий с учётом ограничений."

    lines = [
        f"# Паспорт модели {passport['version']}",
        "", decision, f"Выполнено условий приёмки — {checks['passed'].sum()} из {len(checks)}.", "",
        "Модель отбирает подозрительные сессии на платформе «Авито» для проверки аналитиком. "
        "Положительный класс — бот. Автоматическая блокировка не предусмотрена.",
        "",
        f"Алгоритм — {name}. Файл модели и предобработки — `models/model_v1.joblib`. "
        f"Версия scikit-learn — {passport['sklearn_version']}. Признаков — {len(ALL_FEATURES)}.",
        "",
        "## Данные и выбор порога", "",
        "Сессии из `train.csv` разделены по времени. События взяты из `events.csv`.",
        "",
    ]
    for key in ["train", "validation", "test"]:
        part = passport[key]
        lines.append(f"- {key.capitalize()} — с {part['start']} по {part['end']}. "
                     f"Число сессий — {part['n_sessions']}.")

    lines += [
        "",
        f"Средняя PR-AUC на временных блоках Train равна {passport['cv_pr_auc']:.4f}. "
        f"На Validation выбран порог {passport['threshold']:.8f} по максимуму Precision "
        f"при Recall ≥ {passport['min_recall_target']:.2f}. В расчётах используется полное значение.",
        "", "## Качество на Test", "",
        f"Модель выявила {base.tp} из {n_bots} ботов. Пропущено {base.fn}, "
        f"ложных срабатываний — {base.fp}. Интервалы рассчитаны по {N_BOOTSTRAP} "
        "бутстреп-выборкам сессий.",
        "", f"| Метрика | Оценка | Доверительный интервал {CONFIDENCE_LEVEL:.0%} |",
        "|---|---:|---|",
    ]
    labels = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision": "Precision",
              "recall": "Recall", "f1": "F1", "pr_auc_gain": "Прирост PR-AUC к DummyBaseline"}
    for row in scores.itertuples():
        lines.append(f"| {labels[row.metric]} | {row.value:.4f} | {row.ci_low:.4f} – {row.ci_high:.4f} |")

    lines += ["", "## Условия приёмки", ""]
    for row in checks.itertuples():
        status = "выполнено" if row.passed else "не выполнено"
        lines.append(f"- {labels[row.metric]} — {row.value:.4f} при минимуме {row.minimum:.2f}. "
                     f"Условие {status}.")

    lines += ["", "## Важнейшие признаки и ограничения", "",
              "Среднее снижение PR-AUC после пяти перемешиваний каждого признака на Test", ""]
    for row in importance.head(5).itertuples():
        lines.append(f"- `{row.feature}` — {row.test_drop:.4f}.")

    lines += ["", f"Группы с полнотой ниже общего ориентира {MIN_RECALL:.2f}", ""]
    names = {"android": "Android", "ios": "iOS", "web": "Web"}
    for row in slices[slices["recall"] < MIN_RECALL].itertuples():
        label = f"{row.group} событий" if row.slice == "activity" else names.get(row.group, row.group)
        lines.append(f"- {label} — выявлено {row.tp} из {row.n_bots} ботов, Recall {row.recall:.4f}.")
    lines += [
        "",
        "Оценка на iOS основана на малом числе ботов. Группы по платформе и активности "
        "пересекаются, поэтому суммировать пропуски двух срезов нельзя.",
        "", "## Устойчивость", "",
        f"В двух отдельных опытах изменялись `dt_median` и `dt_q75`. "
        f"Начальное значение генератора — {RANDOM_STATE}. Порог и предобработка сохранены.",
        "",
        "| Сценарий | PR-AUC | Precision | Recall | Пропущено ботов |", "|---|---:|---:|---:|---:|",
    ]
    for title, row in [("Исходные данные", base), ("Шум ±10 %", noise), ("Пропуски у 20 %", missing)]:
        lines.append(f"| {title} | {row.pr_auc:.4f} | {row.precision:.4f} | {row.recall:.4f} | {row.fn} |")

    lines += [
        "",
        "В первом опыте оба признака каждой сессии умножались на один случайный коэффициент "
        "от 0,9 до 1,1. Во втором значения обоих признаков скрывались в случайно выбранных "
        f"сессиях с известными паузами. Число сессий с пропусками выросло с {base.n_missing} "
        f"до {missing.n_missing}. Изменение полноты составило {missing.delta_recall * 100:+.2f} п. п.",
        "",
        "На каждый сценарий приходится один опыт. Решение о приёмке основано на исходном Test.",
        "", "## Мониторинг и пересмотр", "",
        f"Контролируемые признаки для PSI — {', '.join(PSI_FEATURES)}.",
        "",
        f"- При PSI выше {PSI_WARNING:.2f} проверить сдвиг. При PSI выше {PSI_CRITICAL:.2f} "
        "проверить сбор данных и начать внеплановый пересмотр модели.",
        f"- После получения разметки проверить пороги качества, снижение PR-AUC более чем "
        f"на {MAX_PR_AUC_DROP:.2f} относительно Test и разрыв долей ботов более "
        f"{MAX_BOT_SHARE_GAP * 100:g} п. п. При подтверждении ухудшения подготовить новую версию.",
        "- После четырёх порций провести плановый пересмотр. Для порций без разметки "
        "доступны показатели данных и прогнозов. Результаты по порциям оформляются отдельно.",
        "", "[Репозиторий проекта](https://github.com/panarina-anna/ml_antibot_project)", "",
    ]
    (EVALUATION_DIR / "model_card_v1.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    model, passport, results = load_model()
    train, val, test_sessions, events = prepare_data(passport)

    params = json.loads(results.loc["SoftVotingEnsemble", "best_params"])
    if params["HistGradientBoosting"] != passport["best_params"]:
        raise ValueError("Параметры бустинга в ансамбле отличаются от модели v1.")

    forest = restore_forest(train, passport, params["RandomForest"])
    scores = predict_scores(
        model, forest, params["weights"], val[ALL_FEATURES], train["target"].mean()
    )
    y_val = val["target"].to_numpy(dtype=int)
    thresholds = check_validation(y_val, scores, passport, results)
    print("Метрики и пороги совпали с отчётом v1.")

    # Фиксируем все три порога до расчётов на Test.
    name = passport["model_name"]
    cost_threshold, curve = select_cost_threshold(y_val, scores[name])
    variants = {"standard": 0.5, "working": thresholds[name], "cost": cost_threshold}
    val_table = compare_thresholds("Validation", y_val, scores[name], variants)

    # Только после сверки на Validation переходим к отложенной части train.csv.
    test = build_dataset(test_sessions, events)
    y_test = test["target"].to_numpy(dtype=int)
    test_scores = predict_scores(
        model, forest, params["weights"], test[ALL_FEATURES], train["target"].mean()
    )
    metrics = evaluate_models(y_test, test_scores, thresholds)
    summary = pd.DataFrame.from_dict(metrics, orient="index")
    summary.index.name = "model_name"
    summary["threshold"] = pd.Series(thresholds)
    summary["cv_pr_auc"] = results["cv_pr_auc"]
    summary.loc["HistGradientBoosting", "cv_pr_auc"] = passport["cv_pr_auc"]
    summary["test_minus_cv"] = summary["pr_auc"] - summary["cv_pr_auc"]
    print(f"\nTest: {len(y_test)} сессий, из них ботов — {y_test.sum()}")
    columns = ["pr_auc", "roc_auc", "precision", "recall", "f1"]
    print(summary[columns].round(4).to_string(na_rep="—"))
    print("\nСравнение PR-AUC на Test и кросс-валидации")
    print(summary[["pr_auc", "cv_pr_auc", "test_minus_cv"]].round(4).to_string())

    print(f"\nПарный бутстреп: {N_BOOTSTRAP} повторений")
    intervals = paired_bootstrap(y_test, test_scores, thresholds, metrics)
    checks = check_acceptance(metrics)
    print("\nУсловия приёмки v1")
    print(checks.round(4).to_string(index=False))
    print("Все условия выполнены." if checks["passed"].all() else "Модель требует доработки.")

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EVALUATION_DIR / "test_metrics_v1.csv", na_rep="NA")
    intervals.to_csv(EVALUATION_DIR / "bootstrap_v1.csv", index=False, na_rep="NA")
    checks.to_csv(EVALUATION_DIR / "acceptance_v1.csv", index=False)
    test_table = compare_thresholds("Test", y_test, test_scores[name], variants)
    comparison = pd.concat([val_table, test_table], ignore_index=True)
    comparison.to_csv(EVALUATION_DIR / "thresholds_v1.csv", index=False, na_rep="NA")
    print(f"\nСравнение порогов для {name}")
    cols = ["split", "variant", "threshold", "fp", "fn", "recall", "cost"]
    print(comparison[cols].round(6).to_string(index=False))
    if cost_threshold == thresholds[name]:
        print("Порог по цене ошибок совпал с рабочим порогом v1.")

    EVALUATION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_cost(curve, val_table)
    plot_curves(y_test, test_scores[name], metrics[name], test_table)
    plot_matrices(test_table)

    slices = evaluate_slices(test, test_scores[name], thresholds[name])
    slices.to_csv(EVALUATION_DIR / "slices_v1.csv", index=False, na_rep="NA", encoding="utf-8-sig")
    plot_slices(slices)
    cols = ["group", "n_sessions", "n_bots", "fp", "fn", "pr_auc", "precision", "recall"]
    for column, title in [("primary_platform", "Платформа"), ("activity", "Число событий")]:
        print(f"\nTest. {title}")
        part = slices.loc[slices["slice"] == column, cols]
        print(part.round(4).to_string(index=False, na_rep="—"))

    print("\nПерестановочная важность признаков на Validation и Test")
    importance = feature_importance(model, val, test)
    importance.to_csv(EVALUATION_DIR / "permutation_importance_v1.csv", index=False)
    print(importance[["feature", "val_drop", "test_drop"]].head(5).round(4).to_string(index=False))

    print("\nЧастичная зависимость для трёх важнейших числовых признаков")
    pdp = partial_dependence(model, test, importance)
    pdp.to_csv(EVALUATION_DIR / "pdp_v1.csv", index=False)

    local = explain_predictions(model, train, test, test_scores[name], thresholds[name])
    local.to_csv(EVALUATION_DIR / "local_explanations_v1.csv", index=False, na_rep="NA")
    print("\nПризнаки с наибольшим изменением оценки в каждой сессии")
    for case in ["TP", "FP", "FN"]:
        part = local.loc[local["case"] == case].head(3)
        cols = ["case", "test_row", "feature", "score", "new_score", "delta"]
        print(part[cols].round(5).to_string(index=False))

    robustness = check_robustness(model, test, thresholds[name])
    robustness.to_csv(EVALUATION_DIR / "robustness_v1.csv", index=False)
    print("\nУстойчивость модели на Test")
    cols = ["scenario", "pr_auc", "precision", "recall", "fp", "fn", "delta_pr_auc"]
    print(robustness[cols].round(4).to_string(index=False))
    save_model_card(passport, intervals, checks, slices, importance, robustness)
    print(f"Результаты сохранены в {EVALUATION_DIR}")


if __name__ == "__main__":
    main()
