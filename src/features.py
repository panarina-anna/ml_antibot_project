import numpy as np
import pandas as pd

from src.config import (
    CONTACT_EVENTS,
    ENGAGEMENT_EVENTS,
    SCRAPING_EVENTS,
    SUSPICIOUS_UA_REGEX,
)
from src.quality import check_and_clean_data

CATEGORICAL_FEATURES = ["primary_platform"]

NUMERIC_FEATURES = [
    "cookie_age_hours",
    # Интенсивность и структура активности для гипотезы H2
    "events_count",
    "active_duration_sec",
    "events_per_minute",
    "unique_event_types",
    # Темп действий и паузы
    "dt_median",
    "dt_std",
    "fast_events_share",
    # Глубина поиска для гипотезы H1
    "search_page_max",
    "search_page_mean",
    "unique_search_queries",
    # Широта просмотра объявлений
    "unique_items",
    "unique_categories",
    "unique_locations",
    # Профиль типов действий
    "scraping_share",
    "engagement_share",
    "contact_share",
    # Технические сигналы для гипотезы H3 и курсор мыши
    "is_suspicious_ua",
    "pointer_share",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_features(sessions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=sessions["cookie_id"].astype(str))
    feat.index.name = "cookie_id"

    age_h = (sessions["window_start_ts"] - sessions["cookie_created_at"]).dt.total_seconds() / 3600.0
    feat["cookie_age_hours"] = age_h.clip(lower=0.0).values

    if events.empty:
        feat["primary_platform"] = "other"
        for col in NUMERIC_FEATURES:
            if col not in feat.columns:
                feat[col] = 0.0
        return feat[ALL_FEATURES].reset_index()

    ev = events.sort_values(["cookie_id", "event_ts"]).copy()

    ev["dt_sec"] = ev.groupby("cookie_id")["event_ts"].diff().dt.total_seconds()
    ev["is_fast"] = np.where(ev["dt_sec"].notna(), (ev["dt_sec"] <= 3.0).astype(float), np.nan)

    # Флаги поведенческих групп и технических сигналов
    ev["is_scraping"] = ev["event_name"].isin(SCRAPING_EVENTS).astype(float)
    ev["is_engagement"] = ev["event_name"].isin(ENGAGEMENT_EVENTS).astype(float)
    ev["is_contact"] = ev["event_name"].isin(CONTACT_EVENTS).astype(float)
    ev["is_suspicious_ua"] = (
        ev["user_agent"].astype(str).str.lower().str.contains(SUSPICIOUS_UA_REGEX, regex=True, na=False)
    ).astype(float)

    if "pointer_x" in ev.columns and "pointer_y" in ev.columns:
        ev["has_pointer"] = (ev["pointer_x"].notna() & ev["pointer_y"].notna()).astype(float)
    else:
        ev["has_pointer"] = 0.0

    # Агрегация по cookie_id
    agg = ev.groupby("cookie_id").agg(
        events_count=("event_ts", "size"),
        ts_min=("event_ts", "min"),
        ts_max=("event_ts", "max"),
        unique_event_types=("event_name", "nunique"),
        dt_median=("dt_sec", "median"),
        dt_std=("dt_sec", "std"),
        fast_events_share=("is_fast", "mean"),
        search_page_max=("search_page", "max"),
        search_page_mean=("search_page", "mean"),
        unique_search_queries=("search_query", "nunique"),
        unique_items=("item_id", "nunique"),
        unique_categories=("item_category", "nunique"),
        unique_locations=("item_location", "nunique"),
        scraping_share=("is_scraping", "mean"),
        engagement_share=("is_engagement", "mean"),
        contact_share=("is_contact", "mean"),
        is_suspicious_ua=("is_suspicious_ua", "max"),
        pointer_share=("has_pointer", "mean"),
    )

    # Длительность и интенсивность активности
    agg["active_duration_sec"] = (agg["ts_max"] - agg["ts_min"]).dt.total_seconds().clip(lower=0.0)
    agg["events_per_minute"] = agg["events_count"] / (agg["active_duration_sec"] / 60.0 + 1.0)

    # Основная платформа сессии (самая частая)
    primary_plat = (
        ev.groupby(["cookie_id", "platform"])
        .size()
        .reset_index(name="cnt")
        .sort_values(["cookie_id", "cnt"], ascending=[True, False])
        .drop_duplicates("cookie_id")
        .set_index("cookie_id")["platform"]
        .rename("primary_platform")
    )

    # Присоединяем к полному списку сессий (сохраняем даже сессии с 0 событий)
    feat = feat.join(primary_plat, how="left").join(agg, how="left")
    feat["primary_platform"] = feat["primary_platform"].fillna("other")

    # Для счётчиков и долей заполняем пропуски нулями; для пауз и глубины поиска оставляем NaN
    # (их заполнит SimpleImputer(strategy='median') внутри Pipeline строго по обучающей выборке)
    zero_cols = [
        "events_count",
        "active_duration_sec",
        "events_per_minute",
        "unique_event_types",
        "unique_search_queries",
        "unique_items",
        "unique_categories",
        "unique_locations",
        "scraping_share",
        "engagement_share",
        "contact_share",
        "is_suspicious_ua",
        "pointer_share",
    ]
    for col in zero_cols:
        feat[col] = feat[col].fillna(0.0)

    return feat[ALL_FEATURES].reset_index()


def prepare_dataset(sessions_df: pd.DataFrame, events_df: pd.DataFrame, min_sessions: int = 100):
    """Сквозная подготовка: проверка качества Q1–Q8 + очистка + расчёт признаков."""
    sessions_clean, events_clean, report = check_and_clean_data(sessions_df, events_df, min_sessions=min_sessions)
    if report["status"] != "ok":
        return pd.DataFrame(), report

    features_df = build_features(sessions_clean, events_clean)
    meta_cols = ["cookie_id", "window_start_ts"]
    if "target" in sessions_clean.columns:
        meta_cols.append("target")

    result = sessions_clean[meta_cols].merge(features_df, on="cookie_id", how="left")
    return result, report
