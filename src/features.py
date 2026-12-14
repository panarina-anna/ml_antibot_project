import numpy as np
import pandas as pd

from src.config import (
    CONTACT_EVENTS,
    ENGAGEMENT_EVENTS,
    MIN_BATCH_SESSIONS,
    PTR_RIGHT_ZONE_X,
    SCRAPING_EVENTS,
    SCREEN_MAX_X,
    SCREEN_MAX_Y,
    SUSPICIOUS_UA_REGEX,
)
from src.quality import check_and_clean_data

NUMERIC_FEATURES = [
    # Возраст и общая активность
    "cookie_age_hours",
    "events_count",
    "active_duration_sec",
    "events_per_minute",
    "night_morning_share",
    # Ритм пауз между событиями
    "dt_median",
    "dt_mean",
    "dt_std",
    "dt_min",
    "dt_q10",
    "dt_q25",
    "dt_q75",
    "dt_q90",
    "dt_iqr",
    "dt_cv",
    "fast_1s_share",
    "fast_events_share",
    # Охват каталога и глубина обхода
    "unique_event_types",
    "unique_search_queries",
    "unique_items",
    "unique_categories",
    "unique_locations",
    "cat_x_loc",
    "loc_per_cat",
    "categories_per_event",
    "locations_per_event",
    "items_per_category",
    "items_per_location",
    "events_per_item",
    "items_per_query",
    # Поиск и пагинация
    "search_page_mean",
    "search_page_max",
    "search_page_std",
    # Поведенческая структура и последовательность действий
    "scraping_share",
    "engagement_share",
    "contact_share",
    "scraping_to_engagement",
    "event_entropy",
    "same_event_streak",
    # Технические сигналы и расширенная геометрия курсора
    "is_suspicious_ua",
    "pointer_share",
    "web_no_ptr",
    "zero_ptr_share",
    "y_edge_1080_share",
    "edge_ptr_share",
    "x_gt_1300_share",
    "ptr_x_mean",
    "ptr_y_mean",
    "ptr_x_std",
    "ptr_y_std",
    "ptr_x_range",
    "ptr_y_range",
    "ptr_bbox_area",
    "ptr_step_mean",
    "ptr_step_min",
    "n_unique_ua",
]

CATEGORICAL_FEATURES = ["primary_platform"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ZERO_FILL_COLS = [
    "events_count",
    "active_duration_sec",
    "events_per_minute",
    "night_morning_share",
    "unique_event_types",
    "unique_search_queries",
    "unique_items",
    "unique_categories",
    "unique_locations",
    "cat_x_loc",
    "loc_per_cat",
    "categories_per_event",
    "locations_per_event",
    "items_per_category",
    "items_per_location",
    "events_per_item",
    "items_per_query",
    "scraping_share",
    "engagement_share",
    "contact_share",
    "scraping_to_engagement",
    "event_entropy",
    "same_event_streak",
    "is_suspicious_ua",
    "pointer_share",
    "web_no_ptr",
    "n_unique_ua",
]


def _compute_event_entropy(ev: pd.DataFrame, event_col: str) -> pd.Series:
    """Энтропия Шеннона по типам событий внутри сессии."""
    counts = ev.groupby(["cookie_id", event_col]).size()
    totals = counts.groupby(level=0).transform("sum")
    probs = counts / totals
    entropy = -(probs * np.log2(probs + 1e-12)).groupby(level=0).sum()
    return entropy.rename("event_entropy")


def build_features(sessions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=sessions["cookie_id"].astype(str))
    feat.index.name = "cookie_id"

    # Возраст cookie на момент начала суточного окна
    age_h = (sessions["window_start_ts"] - sessions["cookie_created_at"]).dt.total_seconds() / 3600.0
    feat["cookie_age_hours"] = age_h.clip(lower=0.0).values

    if events.empty:
        feat["primary_platform"] = "other"
        for col in NUMERIC_FEATURES:
            if col not in feat.columns:
                feat[col] = 0.0 if col in ZERO_FILL_COLS else np.nan
        return feat[ALL_FEATURES].reset_index()

    ev = events.copy()
    ev["cookie_id"] = ev["cookie_id"].astype(str)
    ev = ev.sort_values(["cookie_id", "event_ts"])

    # Автоопределение названий столбцов
    event_col = next(c for c in ("event_name", "event_type", "event") if c in ev.columns)
    cat_col = next((c for c in ("item_category", "category_id") if c in ev.columns), None)
    loc_col = next((c for c in ("item_location", "location_id") if c in ev.columns), None)

    # Паузы между последовательными событиями
    ev["dt_sec"] = ev.groupby("cookie_id")["event_ts"].diff().dt.total_seconds()
    ev["is_fast_1s"] = np.where(ev["dt_sec"].notna(), (ev["dt_sec"] <= 1.0).astype(float), np.nan)
    ev["is_fast_3s"] = np.where(ev["dt_sec"].notna(), (ev["dt_sec"] <= 3.0).astype(float), np.nan)

    # Первое событие входит в общее число событий, но не считается повтором.
    ev["prev_event"] = ev.groupby("cookie_id")[event_col].shift(1)
    ev["same_as_prev"] = ev[event_col].eq(ev["prev_event"]).fillna(False).astype(float)

    # Ночная и утренняя активность
    ev["is_night_morning"] = ev["event_ts"].dt.hour.between(0, 8).astype(float)

    # Поведенческие группы событий
    ev["is_scraping"] = ev[event_col].isin(SCRAPING_EVENTS).astype(float)
    ev["is_engagement"] = ev[event_col].isin(ENGAGEMENT_EVENTS).astype(float)
    ev["is_contact"] = ev[event_col].isin(CONTACT_EVENTS).astype(float)

    # Технические признаки и расширенная геометрия курсора
    ev["is_suspicious_ua"] = (
        ev["user_agent"].astype(str).str.lower().str.contains(SUSPICIOUS_UA_REGEX, regex=True, na=False)
    ).astype(float)

    has_ptr_cols = "pointer_x" in ev.columns and "pointer_y" in ev.columns
    if has_ptr_cols:
        has_ptr = ev["pointer_x"].notna() & ev["pointer_y"].notna()
        ev["has_pointer"] = has_ptr.astype(float)
        ev["is_zero_ptr"] = np.where(
            has_ptr, ((ev["pointer_x"] == 0) | (ev["pointer_y"] == 0)).astype(float), np.nan
        )
        ev["is_y_edge_1080"] = np.where(
            has_ptr, (ev["pointer_y"] == SCREEN_MAX_Y).astype(float), np.nan
        )
        ev["is_edge_ptr"] = np.where(
            has_ptr,
            (
                (ev["pointer_x"] == 0)
                | (ev["pointer_y"] == 0)
                | (ev["pointer_x"] == SCREEN_MAX_X)
                | (ev["pointer_y"] == SCREEN_MAX_Y)
            ).astype(float),
            np.nan,
        )
        ev["is_x_gt_1300"] = np.where(
            has_ptr, (ev["pointer_x"] > PTR_RIGHT_ZONE_X).astype(float), np.nan
        )

        # Длина шага между последовательными событиями с координатами курсора
        ptr_only = ev.loc[has_ptr, ["cookie_id", "pointer_x", "pointer_y"]].copy()
        if not ptr_only.empty:
            ptr_only["dx"] = ptr_only.groupby("cookie_id")["pointer_x"].diff()
            ptr_only["dy"] = ptr_only.groupby("cookie_id")["pointer_y"].diff()
            ptr_only["step_dist"] = np.sqrt(ptr_only["dx"] ** 2 + ptr_only["dy"] ** 2)
            ptr_step_agg = ptr_only.groupby("cookie_id")["step_dist"].agg(
                ptr_step_mean="mean",
                ptr_step_min="min",
            )
        else:
            ptr_step_agg = pd.DataFrame(columns=["ptr_step_mean", "ptr_step_min"])
    else:
        ev["has_pointer"] = 0.0
        ev["is_zero_ptr"] = np.nan
        ev["is_y_edge_1080"] = np.nan
        ev["is_edge_ptr"] = np.nan
        ev["is_x_gt_1300"] = np.nan
        ptr_step_agg = pd.DataFrame(columns=["ptr_step_mean", "ptr_step_min"])

    g = ev.groupby("cookie_id")

    agg = pd.DataFrame(index=g.size().index)
    agg["events_count"] = g.size().astype(float)

    # Реальная длительность активности внутри окна
    ts_min = g["event_ts"].min()
    ts_max = g["event_ts"].max()
    agg["active_duration_sec"] = (ts_max - ts_min).dt.total_seconds().clip(lower=0.0)
    agg["events_per_minute"] = agg["events_count"] / ((agg["active_duration_sec"] / 60.0) + 1.0)
    agg["night_morning_share"] = g["is_night_morning"].mean()

    # Статистики пауз
    agg["dt_median"] = g["dt_sec"].median()
    agg["dt_mean"] = g["dt_sec"].mean()
    agg["dt_std"] = g["dt_sec"].std()
    agg["dt_min"] = g["dt_sec"].min()
    agg["dt_q10"] = g["dt_sec"].quantile(0.10)
    agg["dt_q25"] = g["dt_sec"].quantile(0.25)
    agg["dt_q75"] = g["dt_sec"].quantile(0.75)
    agg["dt_q90"] = g["dt_sec"].quantile(0.90)
    agg["dt_iqr"] = agg["dt_q75"] - agg["dt_q25"]

    mean_gap = agg["dt_mean"]
    agg["dt_cv"] = agg["dt_std"] / mean_gap.where(mean_gap > 0)
    agg["fast_1s_share"] = g["is_fast_1s"].mean()
    agg["fast_events_share"] = g["is_fast_3s"].mean()

    # Разнообразие и охват каталога
    agg["unique_event_types"] = g[event_col].nunique()
    agg["unique_search_queries"] = g["search_query"].nunique() if "search_query" in ev.columns else 0.0
    agg["unique_items"] = g["item_id"].nunique() if "item_id" in ev.columns else 0.0
    agg["unique_categories"] = g[cat_col].nunique() if cat_col is not None else 0.0
    agg["unique_locations"] = g[loc_col].nunique() if loc_col is not None else 0.0

    # Комбинации и отношения вокруг категорий, локаций и объявлений
    agg["cat_x_loc"] = agg["unique_categories"] * agg["unique_locations"]
    agg["loc_per_cat"] = agg["unique_locations"] / (agg["unique_categories"] + 1.0)
    agg["categories_per_event"] = agg["unique_categories"] / (agg["events_count"] + 1.0)
    agg["locations_per_event"] = agg["unique_locations"] / (agg["events_count"] + 1.0)
    agg["items_per_category"] = agg["unique_items"] / (agg["unique_categories"] + 1.0)
    agg["items_per_location"] = agg["unique_items"] / (agg["unique_locations"] + 1.0)
    agg["events_per_item"] = agg["events_count"] / (agg["unique_items"] + 1.0)
    agg["items_per_query"] = agg["unique_items"] / (agg["unique_search_queries"] + 1.0)

    # Глубина пагинации поиска
    if "search_page" in ev.columns:
        agg["search_page_mean"] = g["search_page"].mean()
        agg["search_page_max"] = g["search_page"].max()
        agg["search_page_std"] = g["search_page"].std()
    else:
        agg["search_page_mean"] = np.nan
        agg["search_page_max"] = np.nan
        agg["search_page_std"] = np.nan

    # Доли поведенческих групп, энтропия и зацикленность
    agg["scraping_share"] = g["is_scraping"].mean()
    agg["engagement_share"] = g["is_engagement"].mean()
    agg["contact_share"] = g["is_contact"].mean()
    agg["scraping_to_engagement"] = (agg["scraping_share"] + 0.01) / (agg["engagement_share"] + 0.01)
    agg["event_entropy"] = _compute_event_entropy(ev, event_col)
    agg["same_event_streak"] = g["same_as_prev"].mean()

    # Технические агрегаты и расширенная геометрия курсора
    agg["is_suspicious_ua"] = g["is_suspicious_ua"].max()
    agg["pointer_share"] = g["has_pointer"].mean()
    agg["zero_ptr_share"] = g["is_zero_ptr"].mean()
    agg["y_edge_1080_share"] = g["is_y_edge_1080"].mean()
    agg["edge_ptr_share"] = g["is_edge_ptr"].mean()
    agg["x_gt_1300_share"] = g["is_x_gt_1300"].mean()

    if has_ptr_cols:
        agg["ptr_x_mean"] = g["pointer_x"].mean()
        agg["ptr_y_mean"] = g["pointer_y"].mean()
        agg["ptr_x_std"] = g["pointer_x"].std()
        agg["ptr_y_std"] = g["pointer_y"].std()
        agg["ptr_x_range"] = g["pointer_x"].max() - g["pointer_x"].min()
        agg["ptr_y_range"] = g["pointer_y"].max() - g["pointer_y"].min()
        agg["ptr_bbox_area"] = agg["ptr_x_range"] * agg["ptr_y_range"]
    else:
        for col in (
            "ptr_x_mean",
            "ptr_y_mean",
            "ptr_x_std",
            "ptr_y_std",
            "ptr_x_range",
            "ptr_y_range",
            "ptr_bbox_area",
        ):
            agg[col] = np.nan

    agg["n_unique_ua"] = g["user_agent"].nunique()

    # Основная платформа
    primary_plat = (
        ev.groupby(["cookie_id", "platform"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["cookie_id", "cnt"], ascending=[True, False])
        .drop_duplicates("cookie_id")
        .set_index("cookie_id")["platform"]
        .rename("primary_platform")
    )

    feat = feat.join(agg, how="left").join(ptr_step_agg, how="left").join(primary_plat, how="left")
    feat["primary_platform"] = feat["primary_platform"].fillna("other")
    feat["web_no_ptr"] = (
        (feat["primary_platform"] == "web") & (feat["pointer_share"].fillna(0.0) == 0.0)
    ).astype(float)

    for col in ZERO_FILL_COLS:
        feat[col] = feat[col].fillna(0.0)

    return feat[ALL_FEATURES].reset_index()


def prepare_dataset(
    sessions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    min_sessions: int = MIN_BATCH_SESSIONS,
):
    sessions_clean, events_clean, report = check_and_clean_data(
        sessions_df, events_df, min_sessions=min_sessions
    )
    if report["status"] != "ok":
        return pd.DataFrame(), report

    features_df = build_features(sessions_clean, events_clean)
    meta_cols = ["cookie_id", "window_start_ts"]
    if "target" in sessions_clean.columns:
        meta_cols.append("target")

    result = sessions_clean[meta_cols].merge(features_df, on="cookie_id", how="left")
    return result, report
