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


def check_required_columns(sessions_df: pd.DataFrame, events_df: pd.DataFrame):
    """Q1. Проверяет наличие обязательных столбцов в обеих таблицах."""
    errors = []
    miss_s = [c for c in REQUIRED_SESSION_COLS if c not in sessions_df.columns]
    miss_e = [c for c in REQUIRED_EVENT_COLS if c not in events_df.columns]
    if miss_s:
        errors.append(f"Q1: в таблице сессий нет столбцов: {miss_s}")
    if miss_e:
        errors.append(f"Q1: в журнале событий нет столбцов: {miss_e}")
    return errors


def check_cookie_id(sessions: pd.DataFrame, events: pd.DataFrame):
    """Q2. Проверяет идентификаторы и их уникальность в таблице сессий."""
    errors = []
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
    return errors


def check_timestamps(sessions: pd.DataFrame, events: pd.DataFrame):
    """Q3. Преобразует даты в рабочих копиях и проверяет границы окон."""
    errors = []
    for col in ("cookie_created_at", "window_start_ts", "window_end_ts"):
        sessions[col] = pd.to_datetime(sessions[col], errors="coerce")
        if sessions[col].isna().any():
            errors.append(f"Q3: ошибка формата даты в столбце {col}.")

    events["event_ts"] = pd.to_datetime(events["event_ts"], errors="coerce")
    if events["event_ts"].isna().any():
        errors.append("Q3: ошибка формата даты в столбце event_ts.")

    if (sessions["window_start_ts"] >= sessions["window_end_ts"]).any():
        errors.append("Q3: есть сессии, где window_start_ts >= window_end_ts.")
    return errors


def check_batch_size(sessions: pd.DataFrame, min_sessions: int = MIN_BATCH_SESSIONS):
    """Q4. Проверяет число уникальных сессий в порции."""
    n_sessions = sessions["cookie_id"].nunique()
    if n_sessions < min_sessions:
        return [f"Q4: слишком мало сессий ({n_sessions} < {min_sessions})."]
    return []


def check_event_window(merged: pd.DataFrame, warnings: list):
    """Q5. Оставляет события с начала окна до его конца, исключая капчу."""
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
    return merged, out_of_window_n, captcha_n


def check_platform(merged: pd.DataFrame, warnings: list):
    """Q6. Нормализует платформы и возвращает маску неизвестных значений."""
    platform = (
        merged["platform"].astype("string").str.strip().str.lower()
        .replace({"desktop": "web", "iphone": "ios"})
    )
    unknown_platform = ~platform.isin(["web", "android", "ios"])
    merged["platform"] = platform.mask(unknown_platform, "other").astype(str)
    if unknown_platform.any():
        warnings.append(f"Q6: событий с неизвестной платформой — {unknown_platform.sum()}.")
    return unknown_platform


def check_numeric_ranges(merged: pd.DataFrame, warnings: list):
    """Q7. Заменяет неверные значения на пропуски и отмечает строки с ошибками."""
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
    return bad_range


def check_duplicates(merged: pd.DataFrame, event_columns, warnings: list):
    """Q8. Удаляет полные дубликаты по исходным столбцам событий."""
    before_dedup = len(merged)
    event_cols = [c for c in event_columns if c in merged.columns]
    merged = merged.drop_duplicates(subset=event_cols).copy()
    dup_n = before_dedup - len(merged)
    dup_share = dup_n / max(before_dedup, 1)
    if dup_share > MAX_DUPLICATE_SHARE:
        warnings.append(
            f"Q8: доля дубликатов ({dup_share:.1%}) выше порога {MAX_DUPLICATE_SHARE:.0%}."
        )
    return merged, dup_n


def check_and_clean_data(
    sessions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    min_sessions: int = MIN_BATCH_SESSIONS,
):
    """Проверяет данные по Q1–Q8 и возвращает сессии, очищенные события и отчёт."""
    warnings = []
    stats = {
        "raw_sessions": len(sessions_df),
        "raw_events": len(events_df),
    }

    errors = check_required_columns(sessions_df, events_df)
    if not errors:
        sessions = sessions_df.copy()
        events = events_df.copy()
        errors.extend(check_cookie_id(sessions, events))
        errors.extend(check_timestamps(sessions, events))
        errors.extend(check_batch_size(sessions, min_sessions))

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

    merged, out_of_window_n, captcha_n = check_event_window(merged, warnings)

    merged, dup_n = check_duplicates(merged, events.columns, warnings)
    unknown_platform = check_platform(merged, warnings)
    bad_range = check_numeric_ranges(merged, warnings)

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
