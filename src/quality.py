import numpy as np
import pandas as pd
from src.config import MAX_DUPLICATE_SHARE, MIN_BATCH_SESSIONS


REQUIRED_SESSION_COLS = [
    "cookie_id",
    "cookie_created_at",
    "window_start_ts",
    "window_end_ts",
]
REQUIRED_EVENT_COLS = [
    "cookie_id",
    "event_ts",
    "event_name",
    "platform",
    "user_agent",
]

def normalize_platform(value) -> str:
    v = str(value).strip().lower()
    if v in ("web", "desktop"):
        return "web"
    if v in ("ios", "iphone"):
        return "ios"
    if v == "android":
        return "android"
    return "other"

def check_and_clean_data(sessions_df: pd.DataFrame, events_df: pd.DataFrame, min_sessions: int = MIN_BATCH_SESSIONS):
    errors = []
    warnings = []
    stats = {
        "raw_sessions": len(sessions_df),
        "raw_events": len(events_df),
    }

    # Q1: наличие обязательных столбцов
    miss_s = [c for c in REQUIRED_SESSION_COLS if c not in sessions_df.columns]
    miss_e = [c for c in REQUIRED_EVENT_COLS if c not in events_df.columns]
    if miss_s:
        errors.append(f"Q1: в таблице сессий нет столбцов: {miss_s}")
    if miss_e:
        errors.append(f"Q1: в журнале событий нет столбцов: {miss_e}")
    if errors:
        return pd.DataFrame(), pd.DataFrame(), {"status": "rejected", "errors": errors, "warnings": warnings, "stats": stats}

    sessions = sessions_df.copy()
    events = events_df.copy()

    # Q2: проверка cookie_id на пропуски и дубликаты
    if sessions["cookie_id"].isna().any() or events["cookie_id"].isna().any():
        errors.append("Q2: есть пропуски в cookie_id.")
    if sessions["cookie_id"].duplicated().any():
        errors.append("Q2: нарушена уникальность cookie_id в таблице сессий.")

    # Q4: минимальный объём порции
    if sessions["cookie_id"].nunique() < min_sessions:
        errors.append(f"Q4: слишком мало сессий ({sessions['cookie_id'].nunique()} < {min_sessions}).")

    # Q3: Корректность временных меток и границ окна
    for col in ("cookie_created_at", "window_start_ts", "window_end_ts"):
        sessions[col] = pd.to_datetime(sessions[col], errors="coerce")
        if sessions[col].isna().any():
            errors.append(f"Q3: ошибка формата даты в столбце {col}.")

    events["event_ts"] = pd.to_datetime(events["event_ts"], errors="coerce")
    if events["event_ts"].isna().any():
        errors.append("Q3: ошибка формата даты в столбце event_ts.")

    if not errors and (sessions["window_start_ts"] >= sessions["window_end_ts"]).any():
        errors.append("Q3: есть сессии, где window_start_ts >= window_end_ts.")

    if errors:
        return pd.DataFrame(), pd.DataFrame(), {"status": "rejected", "errors": errors, "warnings": warnings, "stats": stats}

    sessions["cookie_id"] = sessions["cookie_id"].astype(str)
    events["cookie_id"] = events["cookie_id"].astype(str)
    merged = events.merge(
        sessions[["cookie_id", "window_start_ts", "window_end_ts"]],
        on="cookie_id",
        how="inner",
    )
    total_matched = len(merged)

    # Q5: удаление событий вне окна и утечки captcha_shown
    in_window = (merged["event_ts"] >= merged["window_start_ts"]) & (merged["event_ts"] < merged["window_end_ts"])
    out_of_window_n = int((~in_window).sum())
    merged = merged[in_window].copy()

    captcha_n = int((merged["event_name"] == "captcha_shown").sum())
    merged = merged[merged["event_name"] != "captcha_shown"].copy()
    if out_of_window_n > 0 or captcha_n > 0:
        warnings.append(f"Q5: удалено {out_of_window_n} событий вне окна и {captcha_n} событий captcha_shown.")

    # Q8: удаление полных дубликатов событий
    before_dedup = len(merged)
    event_cols = [c for c in events.columns if c in merged.columns]
    merged = merged.drop_duplicates(subset=event_cols).copy()
    dup_n = before_dedup - len(merged)
    dup_share = dup_n / max(before_dedup, 1)
    if dup_share > MAX_DUPLICATE_SHARE:
        warnings.append(f"Q8: доля дубликатов ({dup_share:.1%}) выше порога {MAX_DUPLICATE_SHARE:.0%}.")

    # Q6: нормализация платформы
    merged["platform"] = merged["platform"].apply(normalize_platform)
    unknown_plat_n = int((merged["platform"] == "other").sum())
    if unknown_plat_n > 0:
        warnings.append(f"Q6: найдено {unknown_plat_n} событий с неизвестной платформой.")

    # Q7: проверка диапазонов search_page и координат мыши
    anomalies_q7 = 0
    if "search_page" in merged.columns:
        merged["search_page"] = pd.to_numeric(merged["search_page"], errors="coerce")
        bad = merged["search_page"].notna() & (merged["search_page"] < 1)
        anomalies_q7 += int(bad.sum())
        merged.loc[bad, "search_page"] = np.nan

    for col in ("pointer_x", "pointer_y"):
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
            bad = merged[col].notna() & (merged[col] < 0)
            anomalies_q7 += int(bad.sum())
            merged.loc[bad, col] = np.nan

    if anomalies_q7 > 0:
        warnings.append(f"Q7: заменено на пропуск {anomalies_q7} некорректных значений search_page/pointer.")

    stats.update({
        "matched_events": total_matched,
        "removed_out_of_window": out_of_window_n,
        "removed_captcha": captcha_n,
        "removed_duplicates": dup_n,
        "clean_events": len(merged),
        "filtered_share": round((out_of_window_n + captcha_n + dup_n) / max(total_matched, 1), 4),
    })

    events_clean = merged.drop(columns=["window_start_ts", "window_end_ts"])
    report = {"status": "ok", "errors": [], "warnings": warnings, "stats": stats}
    return sessions, events_clean, report