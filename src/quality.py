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


def check_and_clean_data(
    sessions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    min_sessions: int = MIN_BATCH_SESSIONS,
):
    """Проверяет данные по Q1–Q8 и возвращает сессии, очищенные события и отчёт."""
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
        report = {"status": "rejected", "errors": errors, "warnings": warnings, "stats": stats}
        return pd.DataFrame(), pd.DataFrame(), report

    sessions = sessions_df.copy()
    events = events_df.copy()

    # Q2: идентификаторы должны быть непустыми строками
    for name, table in (("сессий", sessions), ("событий", events)):
        ids = table["cookie_id"]
        if ids.empty:
            continue
        if ids.isna().any():
            errors.append(f"Q2: в таблице {name} есть пропуски в cookie_id.")
        elif not pd.api.types.is_string_dtype(ids):
            errors.append(f"Q2: в таблице {name} cookie_id должен быть строкой.")
        elif ids.str.strip().eq("").any():
            errors.append(f"Q2: в таблице {name} есть пустые cookie_id.")

    if sessions["cookie_id"].duplicated().any():
        errors.append("Q2: нарушена уникальность cookie_id в таблице сессий.")

    # Q3: корректность временных меток и границ окна
    for col in ("cookie_created_at", "window_start_ts", "window_end_ts"):
        sessions[col] = pd.to_datetime(sessions[col], errors="coerce")
        if sessions[col].isna().any():
            errors.append(f"Q3: ошибка формата даты в столбце {col}.")

    events["event_ts"] = pd.to_datetime(events["event_ts"], errors="coerce")
    if events["event_ts"].isna().any():
        errors.append("Q3: ошибка формата даты в столбце event_ts.")

    if (sessions["window_start_ts"] >= sessions["window_end_ts"]).any():
        errors.append("Q3: есть сессии, где window_start_ts >= window_end_ts.")

    # Q4: минимальный объём порции
    n_sessions = sessions["cookie_id"].nunique()
    if n_sessions < min_sessions:
        errors.append(f"Q4: слишком мало сессий ({n_sessions} < {min_sessions}).")

    if errors:
        report = {"status": "rejected", "errors": errors, "warnings": warnings, "stats": stats}
        return pd.DataFrame(), pd.DataFrame(), report

    merged = events.merge(
        sessions[["cookie_id", "window_start_ts", "window_end_ts"]],
        on="cookie_id",
        how="inner",
        validate="many_to_one",
    )
    total_matched = len(merged)

    # Q5: удаление событий вне окна и утечки captcha_shown
    in_window = (
        (merged["event_ts"] >= merged["window_start_ts"])
        & (merged["event_ts"] < merged["window_end_ts"])
    )
    out_of_window_n = int((~in_window).sum())
    merged = merged[in_window].copy()

    is_captcha = merged["event_name"].eq("captcha_shown").fillna(False)
    captcha_n = int(is_captcha.sum())
    merged = merged[~is_captcha].copy()
    if out_of_window_n > 0 or captcha_n > 0:
        warnings.append(
            f"Q5: удалено {out_of_window_n} событий вне окна "
            f"и {captcha_n} событий captcha_shown внутри окна."
        )

    # Q8: удаляем полные дубликаты до нормализации платформ
    before_dedup = len(merged)
    event_cols = [c for c in events.columns if c in merged.columns]
    merged = merged.drop_duplicates(subset=event_cols).copy()
    dup_n = before_dedup - len(merged)
    dup_share = dup_n / max(before_dedup, 1)
    if dup_share > MAX_DUPLICATE_SHARE:
        warnings.append(
            f"Q8: доля дубликатов ({dup_share:.1%}) выше порога {MAX_DUPLICATE_SHARE:.0%}."
        )

    # Q6: нормализация платформы
    platform = (
        merged["platform"].astype("string").str.strip().str.lower()
        .replace({"desktop": "web", "iphone": "ios"})
    )
    unknown_platform = ~platform.isin(["web", "android", "ios"])
    merged["platform"] = platform.mask(unknown_platform, "other").astype(str)
    if unknown_platform.any():
        warnings.append(f"Q6: событий с неизвестной платформой — {unknown_platform.sum()}.")

    # Q7: проверяем только заполненные значения
    bad_range = pd.Series(False, index=merged.index)
    for col, minimum in (("search_page", 1), ("pointer_x", 0), ("pointer_y", 0)):
        if col not in merged.columns:
            continue

        values = pd.to_numeric(merged[col], errors="coerce")
        bad = merged[col].notna() & (
            values.isna() | ~np.isfinite(values) | (values < minimum)
        )
        merged[col] = values.mask(bad)
        bad_range |= bad

    if bad_range.any():
        warnings.append(
            f"Q7: событий с заменой некорректных значений на пропуски — {bad_range.sum()}."
        )

    # Q5 и Q8 уже удалены. Среди оставшихся строк считаем Q6 и Q7 без повторов.
    removed_n = total_matched - len(merged)
    anomaly_n = removed_n + int((unknown_platform | bad_range).sum())

    stats.update({
        "matched_events": total_matched,
        "removed_out_of_window": out_of_window_n,
        "removed_captcha": captcha_n,
        "removed_duplicates": dup_n,
        "clean_events": len(merged),
        "filtered_share": round(removed_n / total_matched, 4) if total_matched else 0.0,
        "anomaly_share": round(anomaly_n / total_matched, 4) if total_matched else 0.0,
    })

    events_clean = merged.drop(columns=["window_start_ts", "window_end_ts"])
    report = {"status": "ok", "errors": [], "warnings": warnings, "stats": stats}
    return sessions, events_clean, report
