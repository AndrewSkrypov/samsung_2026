from collections import Counter
from contextlib import asynccontextmanager, closing
from html import escape
import json
import os
from pathlib import Path
import sqlite3
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from joblib import load
import pandas as pd
from pydantic import BaseModel, Field
from scipy.spatial.distance import jensenshannon

from journal import FEATURES, describe, threshold

ROOT = Path(__file__).resolve().parent
DB = Path(os.environ.get("JOURNAL_DB", ROOT / "runtime/journal.db"))
NAME = r"^[A-Za-z0-9._-]{1,80}$"
DRIFT_SIZE = 160
DRIFT_THRESHOLD = 0.10


class Event(BaseModel):
    window: str = Field(pattern=NAME)
    station: str = Field(pattern=NAME)
    index: int = Field(ge=0, lt=1000)
    total: int = Field(ge=1, le=1000)
    series: str | None = Field(default=None, pattern=NAME)
    second: int = Field(ge=0, lt=300)
    role: Literal["operator", "engineer"]
    event: Literal["view", "ack", "setpoint", "denied"]


@asynccontextmanager
async def startup(app):
    app.state.model = load(ROOT / "results/model.joblib")
    groups = pd.read_csv(ROOT / "data/drift.csv", encoding="utf-8-sig")
    reference = groups.loc[groups["group"] == "reference", "value"].astype(int)
    app.state.reference = Counter("HMI-%02d" % (i + 1) for i in reference)
    DB.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS windows (
            name TEXT PRIMARY KEY, station TEXT NOT NULL, total INTEGER NOT NULL,
            series TEXT, decision TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS drift (
            series TEXT PRIMARY KEY, distance REAL NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS events (
            window TEXT NOT NULL, idx INTEGER NOT NULL, second INTEGER NOT NULL,
            role TEXT NOT NULL, event TEXT NOT NULL, PRIMARY KEY(window, idx))""")
    yield


app = FastAPI(title="Журнал событий АСУ ТП", lifespan=startup)


def check_drift(db, series):
    if db.execute("SELECT 1 FROM drift WHERE series=?", (series,)).fetchone():
        return
    rows = db.execute("SELECT station FROM windows WHERE series=? AND decision IS NOT NULL",
                      (series,)).fetchall()
    if len(rows) != DRIFT_SIZE:
        return
    current = Counter(row["station"] for row in rows)
    reference = app.state.reference
    keys = sorted(reference.keys() | current.keys())
    value = float(jensenshannon([reference[key] for key in keys], [current[key] for key in keys]))
    db.execute("INSERT INTO drift VALUES (?,?)", (series, value))


@app.post("/events")
def accept(item: Event):
    if item.index >= item.total:
        raise HTTPException(422, "Номер записи выходит за размер окна")

    with closing(sqlite3.connect(DB, timeout=30)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO windows VALUES (?, ?, ?, ?, NULL)",
                   (item.window, item.station, item.total, item.series))
        info = db.execute("SELECT * FROM windows WHERE name = ?", (item.window,)).fetchone()
        if (info["station"], info["total"], info["series"]) != (item.station, item.total, item.series):
            raise HTTPException(409, "Изменились станция или размер окна")
        payload = (item.second, item.role, item.event)
        db.execute("INSERT OR IGNORE INTO events VALUES (?, ?, ?, ?, ?)",
                   (item.window, item.index, *payload))
        saved = db.execute("SELECT second, role, event FROM events WHERE window=? AND idx=?",
                           (item.window, item.index)).fetchone()
        if tuple(saved) != payload:
            raise HTTPException(409, "Под этим номером уже записано другое событие")
        if info["decision"]:
            return json.loads(info["decision"])
        rows = db.execute("SELECT second, role, event FROM events WHERE window=? ORDER BY idx",
                          (item.window,)).fetchall()
        if len(rows) < item.total:
            return dict(window=item.window, received=len(rows), total=item.total, complete=False)
        features = describe(rows)
        model = app.state.model
        frame = pd.DataFrame([features], columns=FEATURES)
        decision = dict(window=item.window, station=item.station, received=len(rows),
                        complete=True, features=features, score=float(model.predict_proba(frame)[0, 1]),
                        alert=bool(model.predict(frame)[0]), rule=threshold(features))
        db.execute("UPDATE windows SET decision=? WHERE name=?",
                   (json.dumps(decision, ensure_ascii=False), item.window))
        if item.series is not None:
            check_drift(db, item.series)
        return decision


@app.get("/windows/{name}")
def window(name: str):
    with closing(sqlite3.connect(DB)) as db:
        db.row_factory = sqlite3.Row
        info = db.execute("SELECT * FROM windows WHERE name=?", (name,)).fetchone()
        if info is None:
            raise HTTPException(404, "Окно не найдено")
        events = db.execute("SELECT idx, second, role, event FROM events WHERE window=? ORDER BY idx",
                            (name,)).fetchall()
    return dict(window=name, station=info["station"], total=info["total"],
                events=[dict(row) for row in events],
                decision=json.loads(info["decision"]) if info["decision"] else None)


@app.get("/status")
def status():
    with closing(sqlite3.connect(DB)) as db:
        count = db.execute("SELECT count(*) FROM events").fetchone()[0]
        all_windows = db.execute("SELECT count(*) FROM windows").fetchone()[0]
        completed, alerts, rules = db.execute("""
            SELECT count(decision), coalesce(sum(json_extract(decision, '$.alert')),0),
                   coalesce(sum(json_extract(decision, '$.rule')),0) FROM windows
        """).fetchone()
        rows = db.execute("SELECT decision FROM windows WHERE decision IS NOT NULL ORDER BY rowid DESC LIMIT 20")
        recent = [json.loads(row[0]) for row in rows]
        drift = [dict(series=name, distance=value, alert=value >= DRIFT_THRESHOLD)
                 for name, value in db.execute("SELECT * FROM drift ORDER BY rowid DESC LIMIT 10")]
    return dict(events=count, windows=completed, pending=all_windows-completed,
                alerts=alerts, rule_alerts=rules, recent=recent, drift=drift)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    state = status()
    counters = "".join(f"# TYPE journal_{key}_total counter\njournal_{key}_total {state[key]}\n"
                       for key in ("events", "windows", "alerts", "rule_alerts"))
    if not state["drift"]:
        return counters
    latest = state["drift"][0]
    return (counters + "# TYPE journal_drift_distance gauge\n"
            + f"journal_drift_distance {latest['distance']}\n"
            + "# TYPE journal_drift_detected gauge\n"
            + f"journal_drift_detected {int(latest['alert'])}\n")


@app.get("/", response_class=HTMLResponse)
def panel():
    state = status()
    rows = []
    for d in state["recent"]:
        name = escape(d["window"])
        rows.append(f"<tr><td><a href='/windows/{name}'>{name}</a></td><td>{escape(d['station'])}</td>"
                    f"<td>{d['received']}</td><td>{d['features']['denied']}</td>"
                    f"<td>{d['features']['setpoint']}</td><td>{d['score']:.3f}</td>"
                    f"<td>{'Да' if d['alert'] else '—'}</td><td>{'Да' if d['rule'] else '—'}</td></tr>")
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Журнал событий АСУ ТП</title><style>
body{{margin:3rem auto;max-width:980px;padding:0 1rem;font:16px Arial;color:#20242a}}
table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;padding:.6rem;border-bottom:1px solid #d5dadf}}
</style><h1>Журнал событий АСУ ТП</h1>
<p>Событий: {state['events']}. Закрыто окон: {state['windows']}. Открыто: {state['pending']}.</p>
<table><thead><tr><th>Окно</th><th>Станция</th><th>События</th><th>Отказы</th>
<th>Уставки</th><th>Оценка</th><th>Модель</th><th>Правило</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></html>"""
