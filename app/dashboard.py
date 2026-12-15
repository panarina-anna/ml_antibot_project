"""Панель мониторинга. Данные читаются из SQLite без повторного запуска модели."""
import json
import sqlite3
from contextlib import closing

import altair as alt
import pandas as pd
import streamlit as st

from src.config import (
    DB_PATH, MAX_PREDICTED_BOT_SHARE, MAX_ANOMALY_SHARE,
    MAX_DUPLICATE_SHARE, MAX_MISSING_PLATFORM_SHARE, PSI_WARNING, PSI_FEATURES,
)
from src.storage import history


def number(value, digits=0):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def top_sessions(db, batch):
    rows = db.execute("""
        SELECT p.cookie_id, p.probability, f.features
        FROM predictions p JOIN sessions_features f USING (batch, cookie_id)
        WHERE p.batch = ? AND p.flag = 1
        ORDER BY p.probability DESC, p.cookie_id LIMIT 5
    """, (batch,))
    result = []
    for key, score, raw in rows:
        features = json.loads(raw)
        platform = features["primary_platform"]
        result.append({
            "Сессия": key,
            "Платформа": {"web": "Web", "ios": "iOS", "android": "Android"}.get(platform, platform),
            "События": int(features["events_count"]),
            "Оценка модели": "> 0,9999" if score > 0.9999 else number(score, 4),
        })
    return result


def card(column, title, values, percent=False):
    digits = 2 if percent else 0
    values = values * 100 if percent else values
    delta = None
    if len(values) > 1:
        change = values.iloc[-1] - values.iloc[-2]
        delta = ("+" if change > 0 else "") + number(change, digits)
        if percent:
            delta += " п. п."
    column.metric(title, number(values.iloc[-1], digits) + (" %" if percent else ""),
                  delta, delta_color="off", border=True)


def chart(values, title, color, limit=None):
    """Порции идут в порядке обработки. Пунктир отмечает границу предупреждения."""
    data = values.rename("value").reset_index()
    data["label"] = [number(x, 2 if limit else 0) for x in values]
    base = alt.Chart(data).encode(
        x=alt.X("batch:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, max(limit or 0, values.max() * 1.2, 1)]),
                axis=alt.Axis(tickCount=4, format="d", tickMinStep=1)),
    )
    bars = base.mark_bar(color=color, size=48, cornerRadiusTopLeft=3,
                         cornerRadiusTopRight=3)
    inside = values.min() >= max(limit or 0, values.max(), 1) * 0.35
    labels = base.mark_text(dy=13 if inside else -10, fontSize=14,
                            color="white" if inside else alt.Undefined).encode(text="label:N")
    plot = bars + labels
    if limit:
        rule = alt.Chart(pd.DataFrame({"limit": [limit]})).mark_rule(
            color="#BA591F", strokeDash=[6, 4]
        ).encode(y="limit:Q")
        plot = rule + plot
    st.markdown(f"**{title}**")
    st.altair_chart(plot.properties(height=145).configure_axis(
        labelFontSize=12, gridOpacity=0.35), width="stretch")


def quality(data):
    row = data.iloc[-1]
    st.markdown("**Качество данных и модели**")
    for title, key, limit in [
        ("Дубликаты", "duplicate_share", MAX_DUPLICATE_SHARE),
        ("Пропуски платформы", "missing_platform_share", MAX_MISSING_PLATFORM_SHARE),
        ("Аномалии", "anomaly_share", MAX_ANOMALY_SHARE),
    ]:
        st.write(f"{title} · {number(row[key] * 100, 2)} % / порог {limit * 100:g} %")
    feature = max(PSI_FEATURES, key=lambda name: row["psi_" + name])
    st.write(f"Макс. PSI · **{number(row.max_psi, 4)}** / порог {number(PSI_WARNING, 2)}")
    st.caption(f"Признак с наибольшим сдвигом — {feature}")
    if not row.has_labels:
        st.info("Для расчёта PR-AUC, точности и полноты нужна полная разметка с примерами обоих классов.")
    else:
        for name, key in [("PR-AUC", "pr_auc"), ("Точность", "precision"), ("Полнота", "recall")]:
            value = number(row[key], 4) if pd.notna(row[key]) else "не определена"
            st.write(f"{name} · {value}")
    if data["has_labels"].any():
        metrics = data[["pr_auc", "precision", "recall"]].rename(
            columns={"pr_auc": "PR-AUC", "precision": "Точность", "recall": "Полнота"}
        )
        st.line_chart(metrics, height=150)


@st.fragment(run_every=10)
def dashboard():
    if not DB_PATH.exists():
        st.info("База ещё не создана. Обработайте первую порцию через src.process_batch.")
        return

    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='runs'").fetchone():
            st.info("База пока пуста. Обработайте первую порцию через src.process_batch.")
            return
        data = history(db)
        last = db.execute("SELECT batch, status, message FROM runs ORDER BY run_id DESC LIMIT 1").fetchone()
        if last and last[1] == "rejected":
            st.error(f"Отклонена порция {last[0]}. {last[2]}")
        if data.empty:
            st.info("Пока нет принятых порций.")
            return

        left, right = st.columns([3, 1], vertical_alignment="center")
        selected = right.selectbox("Порция для просмотра", ["Последняя"] + list(data.index), key="batch")
        if selected != "Последняя":
            data = data.loc[:selected]
        batch = data.index[-1]
        row = data.iloc[-1]
        sessions = top_sessions(db, batch)

    with left:
        st.subheader("Мониторинг сессий")
        status = "Продолжить наблюдение" if row.message == "Продолжить наблюдение" else "Нужна проверка"
        st.caption(f"{batch} · Модель {row.version} · "
                   f"Отмечено {int(row.n_predicted_bots)} из {int(row.n_sessions)} сессий · {status}")
    if row.message != "Продолжить наблюдение":
        st.warning(row.message)
    if row.seconds > 60:
        st.warning("Время обработки порции превысило 60 секунд.")

    columns = st.columns(4)
    card(columns[0], "Сессии", data.n_sessions)
    card(columns[1], "Подозрительные сессии", data.predicted_bot_share, True)
    card(columns[2], "События в отмеченных сессиях", data.predicted_bot_events)
    card(columns[3], "Аномальные события", data.anomaly_share, True)

    left, right = st.columns(2)
    with left:
        limit = MAX_PREDICTED_BOT_SHARE * 100
        chart(data.predicted_bot_share * 100, f"Доля подозрительных сессий, % · порог {limit:g} %",
              "#20618D", limit)
    with right:
        chart(data.predicted_bot_events, "События в подозрительных сессиях", "#128276")

    left, right = st.columns([1.55, 1])
    with left:
        st.markdown("**Сессии с наибольшей оценкой модели**")
        if sessions:
            st.dataframe(pd.DataFrame(sessions), hide_index=True, width="stretch")
        else:
            st.caption("Модель не отметила ни одной сессии.")
        st.caption("Список для проверки аналитиком. Прогноз не подтверждает, что сессия принадлежит боту.")
    with right:
        quality(data)

    with st.expander("История порций и сдвиг признаков"):
        labels = {"n_sessions": "Сессии", "n_predicted_bots": "Отмечено", "n_events": "События",
                  "mean_score": "Средняя оценка", "max_psi": "Макс. PSI", "seconds": "Время, с"}
        table = data[list(labels)].rename(columns=labels).rename_axis("Порция")
        st.dataframe(table.round(4), width="stretch")
        psi = data[["psi_" + f for f in PSI_FEATURES]].copy()
        psi.columns = PSI_FEATURES
        st.line_chart(psi, height=200)


st.set_page_config(page_title="Мониторинг сессий", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 3.8rem; padding-bottom: 1.5rem; max-width: 1280px;}
[data-testid="stMetric"] {border-top: 3px solid #20618D;}
[data-testid="stMetricValue"] {font-size: 1.85rem;}
</style>""", unsafe_allow_html=True)
dashboard()
