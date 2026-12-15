"""API для оценки одной сессии и просмотра последней принятой порции."""
import json
import sqlite3
from functools import lru_cache
from contextlib import closing, contextmanager
from time import perf_counter
from typing import Annotated, Literal, get_args

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from src.config import BASE_DIR, DB_PATH
from src.features import ALL_FEATURES, NUMERIC_FEATURES
from src.registry import read_current, load_version


app = FastAPI(title="Мониторинг сессий", version="1.0")
example = BASE_DIR / "examples" / "session.json"

# Счётчики в хранилище могут быть записаны как 24.0, но не как 24.5.
Count = Annotated[float, Field(ge=0, multiple_of=1)]
PositiveOrZero = Annotated[float, Field(ge=0)]
Share = Annotated[float, Field(ge=0, le=1)]
Flag = Annotated[float, Field(ge=0, le=1, multiple_of=1)]


class Session(BaseModel):
    """Идентификатор и 57 признаков из src.features. Неизвестные значения передаются как null."""

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, str_strip_whitespace=True,
        json_schema_extra={"examples": [json.loads(example.read_text(encoding="utf-8"))]}
        if example.exists() else {},
    )
    cookie_id: str = Field(min_length=1, max_length=128)
    cookie_age_hours: PositiveOrZero
    events_count: Count
    active_duration_sec: PositiveOrZero
    events_per_minute: PositiveOrZero
    night_morning_share: Share

    dt_median: PositiveOrZero | None
    dt_mean: PositiveOrZero | None
    dt_std: PositiveOrZero | None
    dt_min: PositiveOrZero | None
    dt_q10: PositiveOrZero | None
    dt_q25: PositiveOrZero | None
    dt_q75: PositiveOrZero | None
    dt_q90: PositiveOrZero | None
    dt_iqr: PositiveOrZero | None
    dt_cv: PositiveOrZero | None
    fast_1s_share: Share | None
    fast_events_share: Share | None

    unique_event_types: Count
    unique_search_queries: Count
    unique_items: Count
    unique_categories: Count
    unique_locations: Count
    cat_x_loc: Count
    loc_per_cat: PositiveOrZero
    categories_per_event: Share
    locations_per_event: Share
    items_per_category: PositiveOrZero
    items_per_location: PositiveOrZero
    events_per_item: PositiveOrZero
    items_per_query: PositiveOrZero
    search_page_mean: float | None = Field(ge=1)
    search_page_max: float | None = Field(ge=1)
    search_page_std: PositiveOrZero | None

    scraping_share: Share
    engagement_share: Share
    contact_share: Share
    scraping_to_engagement: PositiveOrZero
    # В расчёте энтропии к вероятности добавляется 1e-12 перед логарифмом.
    event_entropy: float = Field(ge=-1e-10)
    same_event_streak: Share
    is_suspicious_ua: Flag
    pointer_share: Share
    web_no_ptr: Flag
    zero_ptr_share: Share | None
    y_edge_1080_share: Share | None
    edge_ptr_share: Share | None
    x_gt_1300_share: Share | None
    ptr_x_mean: PositiveOrZero | None
    ptr_y_mean: PositiveOrZero | None
    ptr_x_std: PositiveOrZero | None
    ptr_y_std: PositiveOrZero | None
    ptr_x_range: PositiveOrZero | None
    ptr_y_range: PositiveOrZero | None
    ptr_bbox_area: PositiveOrZero | None
    ptr_step_mean: PositiveOrZero | None
    ptr_step_min: PositiveOrZero | None
    n_unique_ua: Count
    primary_platform: Literal["web", "android", "ios", "other"]


@lru_cache(maxsize=1)
def cached_model(version):
    model, passport = load_version(version)
    templates = None
    if version == "v1":
        prep = model["prep"]
        numeric = prep.named_transformers_["num"]
        # В v1 числа проходят только через заполнение пропусков без масштабирования.
        expected = ["num__" + name for name in NUMERIC_FEATURES]
        if (list(numeric.named_steps) == ["imputer"]
                and list(prep.get_feature_names_out()[:len(expected)]) == expected):
            platforms = get_args(Session.model_fields["primary_platform"].annotation)
            frame = pd.DataFrame(float("nan"), index=range(len(platforms)), columns=NUMERIC_FEATURES)
            frame["primary_platform"] = platforms
            # Медианы и коды платформ получаем из обученного преобразователя.
            templates = dict(zip(platforms, prep.transform(frame)))
    return model, passport, templates


def active_model():
    """Перечитываем только указатель. Модель загружаем при смене версии."""
    try:
        return cached_model(read_current()["active_version"])
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(503, "Не удалось загрузить активную модель.") from error


@contextmanager
def database():
    """Открываем SQLite только для чтения. При отсутствии файла не создаём пустую базу."""
    try:
        with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            yield db
    except sqlite3.Error as error:
        raise HTTPException(503, "Хранилище недоступно. Проверьте загрузку порций.") from error


@app.get("/health")
def health() -> dict[str, str]:
    """Проверка доступности модели и таблиц для расчёта показателей."""
    with database() as db:
        db.execute("SELECT r.batch, m.value FROM runs r JOIN metrics_history m USING(batch) LIMIT 1")
    _, passport, _ = active_model()
    return {"status": "ok", "model_version": passport["version"]}


@app.get("/metrics")
def metrics() -> dict:
    """Показатели последней успешно обработанной порции."""
    with database() as db:
        row = db.execute("""
            SELECT batch, version, seconds, message FROM runs
            WHERE status = 'ok' ORDER BY run_id DESC LIMIT 1
        """).fetchone()
        if row is None:
            raise HTTPException(404, "Нет принятых порций.")
        batch, version, seconds, message = row
        values = dict(db.execute(
            "SELECT metric, value FROM metrics_history WHERE batch = ?", (batch,)
        ))
    values["has_labels"] = bool(values["has_labels"])
    for key in ["n_sessions", "n_predicted_bots", "n_events", "predicted_bot_events"]:
        values[key] = int(values[key])
    return {"batch": batch, "model_version": version, "seconds": seconds,
            "message": message, **values}


def score_session(session, model, templates):
    values = session.model_dump()
    if templates is not None:
        # Используем копию, чтобы запросы не влияли друг на друга.
        row = templates[session.primary_platform].copy()
        for i, key in enumerate(NUMERIC_FEATURES):
            if values[key] is not None:
                row[i] = values[key]
        return float(model["model"].predict_proba(row.reshape(1, -1))[0, 1])

    # Для других версий сохраняем полный конвейер модели.
    row = [values[key] if values[key] is not None else float("nan") for key in ALL_FEATURES]
    data = pd.DataFrame([row], columns=ALL_FEATURES)
    return float(model.predict_proba(data)[0, 1])


@app.post("/predict")
def predict(session: Session, response: Response) -> dict:
    """Прогноз по одной сессии без записи в историю порций."""
    start = perf_counter()
    model, passport, templates = active_model()
    probability = score_session(session, model, templates)
    response.headers["X-Predict-Ms"] = f"{(perf_counter() - start) * 1000:.3f}"
    threshold = passport["threshold"]
    return {
        "cookie_id": session.cookie_id,
        "probability": probability,
        "flag": int(probability >= threshold),
        "threshold": threshold,
        "model_version": passport["version"],
    }
