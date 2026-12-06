"""AI analyst API: ask the fraud warehouse a question in plain English."""
from __future__ import annotations

import os
import time

import httpx
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, make_asgi_app
from pydantic import BaseModel, Field

from fraud import analyst, runtime

SCORER = os.getenv("SCORER_URL", "http://scorer.fraud.svc.cluster.local:8000")
app = FastAPI(title="fraud-analyst")
app.mount("/metrics", make_asgi_app())
asked = Counter("analyst_questions_total", "Questions answered", ["engine", "outcome"])
_conn = None


def conn():
    global _conn
    if _conn is None or _conn.closed:
        _conn = runtime.connect("analyst", retries=5)
    return _conn


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def run(sql: str):
    cur = conn().execute(sql)
    cols = [d.name for d in cur.description]
    rows = cur.fetchall()
    return cols, rows


@app.post("/ask")
def ask(q: Question):
    t0 = time.perf_counter()
    models = [r[0] for r in conn().execute("SELECT version FROM mart.models ORDER BY created_ts").fetchall()]
    engine, explanation = "semantic-planner", ""
    p = analyst.plan(q.question, models)
    sql = p.sql
    try:
        llm = analyst.llm_sql(q.question)
        if llm:
            sql, explanation = llm
            engine = "claude"
    except Exception as e:  # fall back to the planner if the model is unavailable
        runtime.log.warning("LLM unavailable: %s", e)
    try:
        safe = analyst.guard(sql)
    except analyst.UnsafeQuery as e:
        asked.labels(engine, "refused").inc()
        raise HTTPException(400, f"refused: {e}")
    cols, rows = run(safe)
    if engine == "semantic-planner":
        answer = analyst.summarise(p, cols, rows)
    else:
        answer = explanation or f"{len(rows)} rows."
    extra = None
    if p.intent == "explain_payment" and engine == "semantic-planner" and rows:
        extra = explain_via_scorer(p.notes[0])
    asked.labels(engine, "answered").inc()
    return {"question": q.question, "engine": engine, "sql": safe, "answer": answer,
            "columns": cols, "rows": [[_json(v) for v in r] for r in rows[:50]],
            "explanation": extra, "ms": round((time.perf_counter() - t0) * 1000, 1)}


class Sql(BaseModel):
    sql: str = Field(min_length=6, max_length=4000)


@app.post("/query")
def query(q: Sql):
    """For analysts who prefer SQL: the same guard rails apply to their queries."""
    try:
        safe = analyst.guard(q.sql)
    except analyst.UnsafeQuery as e:
        asked.labels("sql", "refused").inc()
        raise HTTPException(400, f"refused: {e}")
    cols, rows = run(safe)
    asked.labels("sql", "answered").inc()
    return {"sql": safe, "columns": cols, "rows": [[_json(v) for v in r] for r in rows[:50]]}


def explain_via_scorer(payment_id: str):
    """Why a payment was flagged: the stored features go to the scorer's explain endpoint (SHAP values)."""
    row = conn().execute("SELECT features FROM mart.decision_features WHERE payment_id = %s", (payment_id,)).fetchone()
    if not row:
        return None
    return httpx.post(f"{SCORER}/explain", json={"features": row[0]}, timeout=5).json()


def _json(v):
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if v is None or isinstance(v, (int, float, str, bool)):
        return v
    return float(v)


@app.get("/health")
def health():
    return {"ok": True, "llm": bool(os.getenv("ANTHROPIC_API_KEY"))}
