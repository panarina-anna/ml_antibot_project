import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    EVENTS_PATH,
    FIGURES_DIR,
    MIN_RECALL,
    MODELS_DIR,
    OOT_TRAIN_FRAC,
    OOT_VAL_FRAC,
    RANDOM_STATE,
    REPORTS_DIR,
    TRAIN_PATH,
)
from src.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    prepare_dataset,
)


def make_preprocessor(scale_numeric: bool, numeric_features=None) -> ColumnTransformer:
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="other")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_features),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def select_threshold(y_true: np.ndarray, y_proba: np.ndarray, min_recall: float) -> float:
    """Подбирает порог вероятности, максимизируя Precision при Recall >= min_recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    p = precision[:-1]
    r = recall[:-1]

    valid = np.where(r >= min_recall)[0]
    if len(valid) == 0:
        return 0.5

    f1 = 2 * p[valid] * r[valid] / (p[valid] + r[valid] + 1e-12)
    best_idx = valid[np.lexsort((f1, p[valid]))[-1]]
    return float(thresholds[best_idx])


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def save_pr_curves(curves: dict, y_val: np.ndarray, min_recall: float, out_path: Path):
    plt.figure(figsize=(9, 6))
    baseline_rate = float(y_val.mean())
    plt.axhline(
        y=baseline_rate,
        linestyle="--",
        color="gray",
        linewidth=1.5,
        label=f"DummyBaseline (PR-AUC = {baseline_rate:.3f})",
    )

    for name, (y_proba, pr_auc) in curves.items():
        if name == "DummyBaseline":
            continue
        p, r, _ = precision_recall_curve(y_val, y_proba)
        lw = 2.4 if name in ("HistGradientBoosting", "SoftVotingEnsemble") else 1.5
        plt.plot(r, p, linewidth=lw, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    plt.axvline(
        x=min_recall,
        linestyle=":",
        color="crimson",
        linewidth=1.6,
        label=f"Мин. Recall = {min_recall:.2f}",
    )
    plt.title("Сравнение PR-кривых моделей на валидационной выборке")
    plt.xlabel("Полнота (Recall)")
    plt.ylabel("Точность (Precision)")
    plt.xlim(0.0, 1.02)
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_model_comparison(results: list, out_path: Path):
    df_res = pd.DataFrame(results).sort_values("cv_pr_auc", ascending=True)
    y_pos = np.arange(len(df_res))
    height = 0.36

    plt.figure(figsize=(10, 5.8))
    val_bars = plt.barh(
        y_pos + height / 2,
        df_res["val_pr_auc"],
        height=height,
        color="#1f77b4",
        label="Val PR-AUC",
    )
    cv_bars = plt.barh(
        y_pos - height / 2,
        df_res["cv_pr_auc"],
        height=height,
        color="#a6cee3",
        label="CV PR-AUC (TimeSeriesSplit)",
    )

    for bar, v in zip(val_bars, df_res["val_pr_auc"]):
        plt.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)
    for bar, v in zip(cv_bars, df_res["cv_pr_auc"]):
        plt.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5)

    plt.yticks(y_pos, df_res["model_name"])
    plt.xlim(0.0, 1.02)
    plt.xlabel("PR-AUC")
    plt.title("Сравнение моделей по метрике PR-AUC на кросс-валидации и валидационной выборке")
    plt.grid(axis="x", alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_threshold_plot(
    y_val: np.ndarray, y_proba: np.ndarray, best_thr: float, model_name: str, out_path: Path
):
    p, r, thr = precision_recall_curve(y_val, y_proba)
    p, r = p[:-1], r[:-1]
    f1 = 2 * p * r / (p + r + 1e-12)

    plt.figure(figsize=(9, 5.5))
    plt.plot(thr, p, label="Precision", linewidth=1.8)
    plt.plot(thr, r, label="Recall", linewidth=1.8)
    plt.plot(thr, f1, "--", label="F1-score", linewidth=1.8)
    plt.axvline(
        x=best_thr,
        linestyle=":",
        color="crimson",
        linewidth=1.8,
        label=f"Порог = {best_thr:.3f}",
    )
    plt.title(f"Подбор порога отсечения для модели {model_name}")
    plt.xlabel("Порог вероятности")
    plt.ylabel("Значение метрики")
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_feature_importance(
    model, X_val: pd.DataFrame, y_val: np.ndarray, model_name: str, out_path: Path
):
    perm = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp = pd.Series(perm.importances_mean, index=X_val.columns).sort_values(ascending=False)
    top = imp.head(15).iloc[::-1]

    plt.figure(figsize=(9, 6))
    top.plot(kind="barh", color="#2b7bba")
    plt.title(f"Топ-15 наиболее важных признаков ({model_name})")
    plt.xlabel("Снижение PR-AUC при перемешивании признака")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def split_by_date(dataset: pd.DataFrame):
    """Делит сессии по целым дням начала окна, сохраняя порядок дат."""
    dataset = dataset.sort_values("window_start_ts", kind="stable").reset_index(drop=True)
    days = dataset["window_start_ts"].dt.normalize()
    if days.isna().any():
        raise ValueError("Для разбиения нужны даты начала всех окон.")

    # Накопленное число сессий к концу каждого дня.
    cumulative = dataset.groupby(days).size().cumsum()
    n = len(dataset)

    # Если граница попала внутрь дня, весь этот день уходит в следующую выборку.
    train_end = cumulative.searchsorted(n * OOT_TRAIN_FRAC, side="right")
    val_end = cumulative.searchsorted(n * (OOT_TRAIN_FRAC + OOT_VAL_FRAC), side="right")

    if not 0 < train_end < val_end < len(cumulative):
        raise ValueError("При заданных долях не получается выделить три непустых периода.")

    val_start = cumulative.index[train_end]
    test_start = cumulative.index[val_end]

    train_df = dataset[days < val_start]
    val_df = dataset[(days >= val_start) & (days < test_start)]
    test_df = dataset[days >= test_start]
    return train_df, val_df, test_df


def make_time_splits(train_df: pd.DataFrame, n_splits: int = 4):
    """Формирует общие для всех моделей блоки по целым дням внутри Train."""
    days = train_df["window_start_ts"].dt.normalize()
    unique_days = days.drop_duplicates().sort_values().to_numpy()
    if len(unique_days) <= n_splits:
        raise ValueError(f"Для {n_splits} блоков нужно минимум {n_splits + 1} дней в Train.")

    splits = []
    for train_days, check_days in TimeSeriesSplit(n_splits=n_splits).split(unique_days):
        train_idx = np.flatnonzero(days.isin(unique_days[train_days]))
        check_idx = np.flatnonzero(days.isin(unique_days[check_days]))
        splits.append((train_idx, check_idx))

    return splits


def run_linear_experiment(X_train, y_train, cv_splits):
    """Сравнивает L1 и L2 по одним и тем же временным блокам Train."""
    c_values = [0.001, 0.01, 0.05, 0.2, 0.5, 1.0, 3.0, 10.0]
    results = []
    best_models = {}
    coefficients = []

    for penalty in ("L1", "L2"):
        start = time.perf_counter()
        best_score = -np.inf

        # В новых версиях scikit-learn вид регуляризации задаётся через l1_ratio.
        if LogisticRegression().get_params().get("penalty", "deprecated") == "deprecated":
            settings = {"l1_ratio": 1.0 if penalty == "L1" else 0.0}
        else:
            settings = {"penalty": penalty.lower()}

        for c in c_values:
            model = LogisticRegression(
                solver="liblinear", C=c, class_weight="balanced",
                max_iter=2000, random_state=RANDOM_STATE, **settings
            )
            pipe = Pipeline([("prep", make_preprocessor(True)), ("model", model)])
            scores = cross_val_score(
                pipe, X_train, y_train, cv=cv_splits, scoring="average_precision",
                n_jobs=-1, error_score="raise",
            )

            # Качество оцениваем на CV, а число коэффициентов — после обучения на Train.
            pipe.fit(X_train, y_train)
            weights = pipe.named_steps["model"].coef_[0]
            results.append({
                "penalty": penalty,
                "C": c,
                "cv_pr_auc": scores.mean(),
                "cv_pr_auc_std": scores.std(),
                **{f"cv_fold_{i}": score for i, score in enumerate(scores, 1)},
                "nonzero_coef": np.count_nonzero(weights),
                "total_coef": len(weights),
            })

            if scores.mean() > best_score:
                best_score = scores.mean()
                best_pipe, best_c, best_scores = pipe, c, scores

        params = {"penalty": penalty, "C": best_c, "solver": "liblinear"}
        best_models[f"LogisticRegression_{penalty}"] = (
            best_pipe, best_scores, params, time.perf_counter() - start
        )

        # После OneHotEncoder у каждой платформы свой коэффициент.
        names = best_pipe.named_steps["prep"].get_feature_names_out()
        weights = best_pipe.named_steps["model"].coef_[0]
        table = pd.DataFrame({
            "penalty": penalty,
            "C": best_c,
            "feature": [name.split("__", 1)[-1] for name in names],
            "coefficient": weights,
            "abs_coefficient": np.abs(weights),
        }).sort_values("abs_coefficient", ascending=False)
        coefficients.append(table)
        print(f"   {penalty}: C={best_c:g}, CV PR-AUC={best_score:.4f}, "
              f"ненулевых коэффициентов {np.count_nonzero(weights)} из {len(weights)}")
        print(table[["feature", "coefficient"]].head(5).round(4).to_string(index=False))

    results = pd.DataFrame(results)
    coefficients = pd.concat(coefficients, ignore_index=True)
    results.to_csv(REPORTS_DIR / "regularization.csv", index=False)
    coefficients.to_csv(REPORTS_DIR / "logistic_coefficients.csv", index=False)
    save_regularization_plot(results)
    return best_models


def save_regularization_plot(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for penalty, group in results.groupby("penalty"):
        axes[0].plot(group["C"], group["cv_pr_auc"], marker="o", label=penalty)
        axes[1].plot(group["C"], group["nonzero_coef"], marker="o", label=penalty)

    axes[0].set_title("Качество на временных блоках")
    axes[0].set_ylabel("Среднее PR-AUC по 4 блокам")
    axes[1].set_title("Ненулевые коэффициенты на Train")
    axes[1].set_ylabel("Количество коэффициентов")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("C (чем меньше C, тем сильнее регуляризация)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "regularization.png", dpi=180)
    plt.close(fig)


def run_tree_experiment(X_train, y_train, cv_splits):
    """Проверяет влияние глубины дерева при неизменных остальных параметрах."""
    results = []
    min_leaf = 10

    for depth in [*range(1, 16), None]:
        tree = DecisionTreeClassifier(
            max_depth=depth,
            min_samples_leaf=min_leaf,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        pipe = Pipeline([("prep", make_preprocessor(False)), ("model", tree)])

        # В каждом блоке сравниваем обучение на прошлых днях и проверку на следующем.
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv_splits, scoring="average_precision",
            return_train_score=True, n_jobs=-1, error_score="raise",
        )
        train_scores = scores["train_score"]
        cv_scores = scores["test_score"]  # Проверочные дни внутри Train.
        results.append({
            "max_depth": depth if depth is not None else "unlimited",
            "min_samples_leaf": min_leaf,
            "train_pr_auc": train_scores.mean(),
            "cv_pr_auc": cv_scores.mean(),
            "cv_pr_auc_std": cv_scores.std(),
            "gap": train_scores.mean() - cv_scores.mean(),
            **{f"train_fold_{i}": score for i, score in enumerate(train_scores, 1)},
            **{f"cv_fold_{i}": score for i, score in enumerate(cv_scores, 1)},
        })

    # При равном качестве оставляем меньшую глубину.
    results = pd.DataFrame(results)
    best = results.loc[results["cv_pr_auc"].idxmax()]
    results.to_csv(REPORTS_DIR / "tree_depth.csv", index=False)
    save_tree_depth_plot(results)
    print(
        f"   Лучшая глубина при min_samples_leaf={min_leaf}: {best['max_depth']}, "
        f"CV PR-AUC={best['cv_pr_auc']:.4f} ± {best['cv_pr_auc_std']:.4f}"
    )


def save_tree_depth_plot(results):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(results))
    labels = results["max_depth"].replace("unlimited", "Без\nлимита")
    best = results["cv_pr_auc"].idxmax()

    for column, label, color in [
        ("train_pr_auc", "Обучение", "#2166ac"),
        ("cv_pr_auc", "Проверка", "#c55218"),
    ]:
        values = results[column]
        ax.plot(x[:-1], values.iloc[:-1], "o-", color=color, label=label)
        ax.scatter(x[-1], values.iloc[-1], color=color)

    ax.axvline(x[-1] - 0.5, color="gray", linestyle=":", linewidth=1)
    ax.scatter(best, results.loc[best, "cv_pr_auc"], s=130, facecolors="none",
               edgecolors="#8c350c", linewidths=1.6, label="Лучший результат на проверке")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("Максимальная глубина дерева")
    ax.set_ylabel("Среднее PR-AUC по временным блокам")
    ax.set_title("Зависимость качества дерева решений от глубины")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "tree_depth.png", dpi=180)
    plt.close(fig)


def run_feature_experiment(X_train, y_train, cv_splits):
    """Сравнивает наборы признаков на одних и тех же временных блоках Train."""
    # Платформа добавляется к каждому набору отдельно.
    basic = [
        "cookie_age_hours", "events_count", "active_duration_sec",
        "dt_median", "search_page_max", "unique_items", "unique_event_types",
        "is_suspicious_ua", "n_unique_ua",
    ]
    cursor = [
        "pointer_share", "web_no_ptr", "zero_ptr_share", "y_edge_1080_share",
        "edge_ptr_share", "x_gt_1300_share", "ptr_x_mean", "ptr_y_mean",
        "ptr_x_std", "ptr_y_std", "ptr_x_range", "ptr_y_range",
        "ptr_bbox_area", "ptr_step_mean", "ptr_step_min",
    ]
    feature_sets = {
        "basic": basic,
        "without_cursor": [col for col in NUMERIC_FEATURES if col not in cursor],
        "full": NUMERIC_FEATURES,
    }

    # Фиксируем настройки, чтобы при сравнении менялись только признаки.
    models = {
        "LogisticRegression_L2": LogisticRegression(
            solver="liblinear", C=1.0, class_weight="balanced",
            max_iter=2000, random_state=RANDOM_STATE,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }

    results = []
    for name, model in models.items():
        scale = isinstance(model, LogisticRegression)
        for group, numeric in feature_sets.items():
            columns = numeric + CATEGORICAL_FEATURES
            pipe = Pipeline([
                ("prep", make_preprocessor(scale, numeric)),
                ("model", model),
            ])
            scores = cross_val_score(
                pipe, X_train[columns], y_train, cv=cv_splits, scoring="average_precision",
                n_jobs=-1, error_score="raise",
            )

            if group == "basic":
                base_score = scores.mean()
                previous_score = base_score

            results.append({
                "model_name": name,
                "feature_set": group,
                "n_features": len(columns),
                "cv_pr_auc": scores.mean(),
                "cv_pr_auc_std": scores.std(),
                "gain_vs_basic": scores.mean() - base_score,
                "gain_vs_previous": scores.mean() - previous_score,
                **{f"cv_fold_{i}": score for i, score in enumerate(scores, 1)},
            })
            previous_score = scores.mean()
            print(f"   {name}, {group} ({len(columns)}): "
                  f"CV PR-AUC={scores.mean():.4f} ± {scores.std():.4f}")

    results = pd.DataFrame(results)
    results.to_csv(REPORTS_DIR / "feature_comparison.csv", index=False)
    save_feature_comparison(results)


def save_feature_comparison(results):
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = ["Базовый", "Расширенный без курсора", "Полный"]
    colors = ["#9abbd8", "#2775a5", "#cf641c"]
    x = np.arange(2)
    width = 0.24

    for i, (_, group) in enumerate(results.groupby("feature_set", sort=False)):
        label = f"{labels[i]} ({group['n_features'].iloc[0]})"
        bars = ax.bar(x + (i - 1) * width, group["cv_pr_auc"], width,
                      color=colors[i], label=label)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)

    ax.set_xticks(x, ["Логистическая регрессия (L2)", "Градиентный бустинг"])
    ax.set_ylabel("Среднее PR-AUC по временным блокам")
    ax.set_title("Качество моделей на разных наборах признаков", pad=12)
    ax.set_ylim(0, 1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_comparison.png", dpi=180)
    plt.close(fig)


def data_info(sessions):
    """Фиксируем границы выборки и число сессий в паспорте модели."""
    dates = sessions["window_start_ts"]
    return {
        "start": dates.min().date().isoformat(),
        "end": dates.max().date().isoformat(),
        "n_sessions": len(sessions),
    }


def file_md5(path):
    """Контрольная сумма для сверки с .dvc без загрузки всего файла в память."""
    checksum = hashlib.md5()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Обучение и отбор антибот-моделей")
    parser.add_argument("--version", type=str, default="v1", help="Версия модели (например, v1)")
    parser.add_argument("--min-recall", type=float, default=MIN_RECALL, help="Минимальный Recall")
    parser.add_argument("--n-iter", type=int, default=20, help="Число итераций RandomizedSearchCV")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--split-only", action="store_true", help="Проверить разбиение без обучения моделей"
    )
    modes.add_argument(
        "--linear-only", action="store_true", help="Выполнить только сравнение L1 и L2"
    )
    modes.add_argument(
        "--tree-only", action="store_true", help="Проверить только влияние глубины дерева"
    )
    modes.add_argument(
        "--features-only", action="store_true", help="Сравнить только наборы признаков"
    )
    args = parser.parse_args()
    full_run = not (args.split_only or args.linear_only or args.tree_only or args.features_only)

    if full_run:
        if not 0 < args.min_recall <= 1 or args.n_iter < 1:
            parser.error("Нужны 0 < --min-recall <= 1 и --n-iter >= 1.")
        if not args.version.replace("-", "").replace("_", "").isalnum():
            parser.error("В названии версии допустимы буквы, цифры, дефис и подчёркивание.")

        model_path = MODELS_DIR / f"model_{args.version}.joblib"
        meta_path = MODELS_DIR / f"model_{args.version}.json"
        version_report = REPORTS_DIR / f"experiments_{args.version}.csv"
        current_path = MODELS_DIR / "current.json"
        if model_path.exists() or meta_path.exists() or version_report.exists():
            parser.error(f"Версия {args.version} уже существует. Укажите другую через --version.")
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")

    print("1. Хронологическое разбиение по целым дням")
    sessions_df = pd.read_csv(TRAIN_PATH)
    sessions_df["window_start_ts"] = pd.to_datetime(sessions_df["window_start_ts"])
    if sessions_df["cookie_id"].duplicated().any():
        raise ValueError("Q2: нарушена уникальность cookie_id в таблице сессий.")

    train_sessions, val_sessions, test_sessions = split_by_date(sessions_df)
    for name, part in (("Train", train_sessions), ("Validation", val_sessions), ("Test", test_sessions)):
        dates = part["window_start_ts"]
        print(
            f"   {name}: {dates.min():%d.%m.%Y} – {dates.max():%d.%m.%Y}, "
            f"{len(part)} сессий ({len(part) / len(sessions_df):.2%})"
        )

    cv_splits = make_time_splits(train_sessions)
    days = train_sessions["window_start_ts"]
    for i, (train_idx, check_idx) in enumerate(cv_splits, start=1):
        fit_days = days.iloc[train_idx]
        check_days = days.iloc[check_idx]
        print(
            f"   CV {i}: обучение {fit_days.min():%d.%m}–{fit_days.max():%d.%m} "
            f"({len(train_idx)}), проверка {check_days.min():%d.%m}–{check_days.max():%d.%m} "
            f"({len(check_idx)})"
        )

    if args.split_only:
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Отложенные сессии и их события не участвуют в расчёте признаков.
    print("2. Проверка качества (Q1–Q8) и расчёт признаков")
    sessions = train_sessions
    if full_run:
        sessions = pd.concat([train_sessions, val_sessions])
    events = pd.read_csv(EVENTS_PATH)
    events = events[events["cookie_id"].isin(sessions["cookie_id"])]
    dataset, dq_report = prepare_dataset(sessions, events)
    if dq_report["status"] != "ok":
        raise RuntimeError(f"Данные не прошли проверку качества: {dq_report['errors']}")

    # Восстанавливаем порядок сессий, по которому построены индексы блоков.
    dataset = dataset.set_index("cookie_id")
    train_df = dataset.loc[train_sessions["cookie_id"]]
    X_train, y_train = train_df[ALL_FEATURES], train_df["target"].astype(int).values

    for i, (train_idx, check_idx) in enumerate(cv_splits, start=1):
        if len(np.unique(y_train[train_idx])) < 2 or len(np.unique(y_train[check_idx])) < 2:
            raise ValueError(f"В блоке CV {i} для обучения и проверки нужны оба класса.")

    print(
        f"   Признаков: {len(ALL_FEATURES)} "
        f"({len(NUMERIC_FEATURES)} числ., {len(CATEGORICAL_FEATURES)} катег.)"
    )

    if full_run or args.linear_only:
        print("Сравнение логистической регрессии с L1 и L2")
        linear_models = run_linear_experiment(X_train, y_train, cv_splits)

    if full_run or args.tree_only:
        print("Исследование глубины дерева решений")
        run_tree_experiment(X_train, y_train, cv_splits)

    if full_run or args.features_only:
        print("Оценка пользы дополнительных признаков")
        run_feature_experiment(X_train, y_train, cv_splits)

    if not full_run:
        print(f"Результаты сохранены в {REPORTS_DIR}")
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    val_df = dataset.loc[val_sessions["cookie_id"]]
    X_val, y_val = val_df[ALL_FEATURES], val_df["target"].astype(int).values

    candidates = [
        (
            "DummyBaseline",
            "Ориентир",
            Pipeline([("prep", make_preprocessor(False)), ("model", DummyClassifier(strategy="prior"))]),
            None,
        ),
        ("LogisticRegression_L1", "Линейная модель", None, None),
        ("LogisticRegression_L2", "Линейная модель", None, None),
        (
            "DecisionTree",
            "Решающее дерево",
            Pipeline(
                [
                    ("prep", make_preprocessor(False)),
                    ("model", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
                ]
            ),
            {
                "model__max_depth": [4, 6, 7, 8, 12],
                "model__min_samples_leaf": [10, 25, 50, 100],
            },
        ),
        (
            "RandomForest",
            "Случайный лес",
            Pipeline(
                [
                    ("prep", make_preprocessor(False)),
                    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
                ]
            ),
            {
                "model__n_estimators": [200, 350],
                "model__max_depth": [8, 12, 16, None],
                "model__min_samples_leaf": [2, 5, 10, 20],
                "model__max_features": ["sqrt", "log2", 0.5],
                "model__class_weight": ["balanced", "balanced_subsample", None],
            },
        ),
        (
            "HistGradientBoosting",
            "Градиентный бустинг",
            Pipeline(
                [
                    ("prep", make_preprocessor(False)),
                    ("model", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "model__learning_rate": [0.02, 0.04, 0.06, 0.1],
                "model__max_iter": [150, 250, 400],
                "model__max_leaf_nodes": [15, 31, 63],
                "model__min_samples_leaf": [15, 30, 60, 100],
                "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        (
            "MLPClassifier",
            "Нейронная сеть",
            Pipeline(
                [
                    ("prep", make_preprocessor(True)),
                    (
                        "model",
                        MLPClassifier(
                            max_iter=300, early_stopping=True, random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
            {
                "model__hidden_layer_sizes": [(64, 32), (128, 64), (64,)],
                "model__alpha": [1e-4, 1e-3, 1e-2],
                "model__learning_rate_init": [1e-3, 3e-3],
            },
        ),
        # Ансамбль собирается после подбора параметров его моделей.
        ("SoftVotingEnsemble", "Ансамбль (HGB + RF)", None, None),
    ]

    print("3. Обучение и сравнение моделей по кросс-валидации")
    results = []
    fitted_models = {}
    pr_curves = {}
    cv_means = {}
    params_by_model = {}

    for name, family, pipe, param_grid in candidates:
        t0 = time.perf_counter()
        best_params = {}

        if name == "SoftVotingEnsemble":
            pipe = VotingClassifier(
                estimators=[
                    ("hgb", fitted_models["HistGradientBoosting"][0]),
                    ("rf", fitted_models["RandomForest"][0]),
                ],
                voting="soft",
                weights=[0.65, 0.35],
            )
            best_params = {
                "weights": pipe.weights,
                "HistGradientBoosting": params_by_model["HistGradientBoosting"],
                "RandomForest": params_by_model["RandomForest"],
            }

        if name in linear_models:
            # Повторно используем лучшие модели из эксперимента с регуляризацией.
            best_est, scores, best_params, fit_sec = linear_models[name]
        elif param_grid is None:
            # Для базовой модели и ансамбля используем те же четыре блока.
            scores = cross_val_score(
                pipe, X_train, y_train, cv=cv_splits, scoring="average_precision",
                n_jobs=-1, error_score="raise",
            )
            best_est = pipe.fit(X_train, y_train)
        else:
            n_combos = int(np.prod([len(v) for v in param_grid.values()]))
            search = RandomizedSearchCV(
                estimator=pipe,
                param_distributions=param_grid,
                n_iter=min(args.n_iter, n_combos),
                refit=True,  # Обучаем лучшую конфигурацию на всём Train после CV.
                scoring="average_precision",
                cv=cv_splits,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                error_score="raise",
            )
            search.fit(X_train, y_train)
            best_est = search.best_estimator_
            best_params = search.best_params_

            # Берём оценки лучшего набора параметров из уже проведённого поиска.
            scores = np.array([
                search.cv_results_[f"split{i}_test_score"][search.best_index_]
                for i in range(len(cv_splits))
            ])

        if name not in linear_models:
            fit_sec = time.perf_counter() - t0
        cv_mean = float(scores.mean())
        cv_std = float(scores.std())
        cv_means[name] = cv_mean
        params_by_model[name] = best_params

        # Validation используем для порога. У базовой модели порог фиксирован.
        val_proba = best_est.predict_proba(X_val)[:, 1]
        thr = 0.5 if name == "DummyBaseline" else select_threshold(y_val, val_proba, args.min_recall)
        val_m = compute_metrics(y_val, val_proba, thr)

        fitted_models[name] = (best_est, thr, val_proba, val_m)
        pr_curves[name] = (val_proba, val_m["pr_auc"])
        results.append(
            {
                "version": args.version,
                "created_at": created_at,
                "model_name": name,
                "family": family,
                "cv_pr_auc": round(cv_mean, 6),
                "cv_pr_auc_std": round(cv_std, 6),
                **{f"cv_fold_{i}": round(score, 6) for i, score in enumerate(scores, 1)},
                "val_pr_auc": round(val_m["pr_auc"], 4),
                "val_roc_auc": round(val_m["roc_auc"], 4),
                "val_precision": round(val_m["precision"], 4),
                "val_recall": round(val_m["recall"], 4),
                "val_f1": round(val_m["f1"], 4),
                "threshold": round(thr, 4),
                "fit_sec": round(fit_sec, 2),
                "best_params": json.dumps(best_params, ensure_ascii=False),
            }
        )
        print(
            f"   {name:22s} | CV PR-AUC={cv_mean:.4f} ± {cv_std:.4f} | "
            f"Val P={val_m['precision']:.4f} R={val_m['recall']:.4f} | thr={thr:.3f}"
        )

    # Сравнение по среднему PR-AUC на блоках Train, до округления.
    # Базовый прогноз остаётся ориентиром для сравнения.
    best_name = max((name for name in cv_means if name != "DummyBaseline"), key=cv_means.get)
    best_model, best_thr, best_val_proba, best_val_m = fitted_models[best_name]
    print(f"\nЛучшая модель по CV: {best_name} (PR-AUC = {cv_means[best_name]:.4f})")

    # Сохранение графиков
    save_pr_curves(pr_curves, y_val, args.min_recall, FIGURES_DIR / "pr_curves.png")
    save_model_comparison(results, FIGURES_DIR / "model_comparison.png")
    save_threshold_plot(
        y_val, best_val_proba, best_thr, best_name, FIGURES_DIR / "threshold_tuning.png"
    )
    save_feature_importance(
        best_model, X_val, y_val, best_name, FIGURES_DIR / "feature_importance.png"
    )

    # Проверяем, что после загрузки получаем те же вероятности на Validation.
    joblib.dump(best_model, model_path)
    loaded_model = joblib.load(model_path)
    loaded_proba = loaded_model.predict_proba(X_val)[:, 1]
    np.testing.assert_allclose(loaded_proba, best_val_proba, rtol=0, atol=1e-12)

    # Сохраняем сводку последнего запуска и отдельную копию для этой версии.
    summary = pd.DataFrame(results)
    summary["is_best"] = summary["model_name"] == best_name
    summary.to_csv(version_report, index=False)
    summary.to_csv(REPORTS_DIR / "experiments.csv", index=False)

    passport = {
        "version": args.version,
        "model_name": best_name,
        "created_at": created_at,
        "best_params": params_by_model[best_name],
        "random_state": RANDOM_STATE,
        "n_iter": args.n_iter,
        "sklearn_version": sklearn.__version__,
        "selection_metric": "average_precision",
        "experiments_file": version_report.name,
        "data_md5": {path.name: file_md5(path) for path in (TRAIN_PATH, EVENTS_PATH)},
        "train": data_info(train_sessions),
        "validation": data_info(val_sessions),
        "test": data_info(test_sessions),
        "min_recall_target": args.min_recall,
        "threshold": best_thr,
        "val_metrics": best_val_m,
        "cv_pr_auc": cv_means[best_name],
        "cv_n_splits": len(cv_splits),
        "features": ALL_FEATURES,
        "dq_report": dq_report,
    }
    meta_path.write_text(json.dumps(passport, ensure_ascii=False, indent=2), encoding="utf-8")

    # При первом запуске создаём указатель. Замену действующей модели решаем отдельно.
    if not current_path.exists():
        current = {"active_version": args.version, "model_path": f"models/{model_path.name}"}
        current_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        print(f"Активная версия: {args.version}")
    else:
        print("Активная версия не изменена.")

    print(f"Сохранены модель, паспорт и результаты: {model_path}, {meta_path}, {version_report}")


if __name__ == "__main__":
    main()
