"""The AI analyst: plain-English questions in, a checked SQL query and a short answer out.

Investigators and managers ask things like "how much fraud did we miss on transfers in the last
30 minutes?" without writing SQL. Two engines share the same guard rails:

* a built-in semantic planner that maps the question onto a governed set of metrics and
  dimensions (always available, fully deterministic, no data leaves the cluster);
* optionally, a large language model (Claude) that writes the SQL itself, used when an API key is
  configured.

Whatever writes the SQL, it must pass the guard before it runs: one SELECT statement, only the
`mart` business views, no functions that touch the server, and a row limit. It then runs as the
read-only `analyst` database role with a 5-second timeout.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

ALLOWED_VIEWS = {
    "payment_decisions", "fraud_by_minute", "model_performance", "typology_performance",
    "alert_queue", "latency_by_minute", "models", "drift_checks", "platform_events",
}
MAX_ROWS = 200
BLOCKED_FUNCS = {"pg_sleep", "pg_read_file", "pg_ls_dir", "lo_import", "lo_export", "dblink", "set_config",
                 "pg_terminate_backend", "pg_cancel_backend", "current_setting", "pg_read_binary_file"}


class UnsafeQuery(ValueError):
    pass


def guard(sql: str) -> str:
    """Accept only a single read-only query over the business views; return it with a row limit."""
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except sqlglot.errors.ParseError as e:
        raise UnsafeQuery(f"could not parse SQL: {e}") from e
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeQuery("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeQuery("only SELECT queries are allowed")
    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                             exp.Command, exp.Into, exp.Copy)):
            raise UnsafeQuery(f"{node.key.upper()} is not allowed")
        if isinstance(node, exp.Func):
            name = (node.sql_name() if not isinstance(node, exp.Anonymous) else node.name).lower()
            if name in BLOCKED_FUNCS:
                raise UnsafeQuery(f"function {name} is not allowed")
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if t.name in ctes and not t.db:
            continue
        if t.db != "mart" or t.name not in ALLOWED_VIEWS:
            raise UnsafeQuery(f"table {t.sql()} is not one of the analyst's views")
    limit = tree.args.get("limit")
    if limit is None or int(limit.expression.this) > MAX_ROWS:
        tree = tree.limit(MAX_ROWS)
    return tree.sql(dialect="postgres")


# --- the semantic layer ---------------------------------------------------------------------
METRICS = {
    "fraud_value_missed": ("coalesce(sum(amount) FILTER (WHERE is_fraud AND decision = 'approve'), 0)", "fraud value missed", "money"),
    "fraud_value_caught": ("coalesce(sum(amount) FILTER (WHERE is_fraud AND decision <> 'approve'), 0)", "fraud value caught", "money"),
    "fraud_value_blocked": ("coalesce(sum(amount) FILTER (WHERE is_fraud AND decision = 'block'), 0)", "fraud value blocked", "money"),
    "fraud_value": ("coalesce(sum(amount) FILTER (WHERE is_fraud), 0)", "fraud value", "money"),
    "recall": ("round(avg(CASE WHEN decision <> 'approve' THEN 1.0 ELSE 0 END) FILTER (WHERE is_fraud), 4)", "share of fraud caught", "pct"),
    "precision": ("round(avg(CASE WHEN is_fraud THEN 1.0 ELSE 0 END) FILTER (WHERE decision <> 'approve' AND is_labelled), 4)", "share of alerts that were fraud", "pct"),
    "false_alerts": ("count(*) FILTER (WHERE is_fraud = false AND decision <> 'approve')", "false alarms", "count"),
    "customers_blocked": ("count(*) FILTER (WHERE is_fraud = false AND decision = 'block')", "good customers blocked", "count"),
    "alerts": ("count(*) FILTER (WHERE decision <> 'approve')", "alerts", "count"),
    "fraud_payments": ("count(*) FILTER (WHERE is_fraud)", "fraudulent payments", "count"),
    "p99_latency": ("round(percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms)::numeric, 1)", "p99 decision time (ms)", "ms"),
    "avg_latency": ("round(avg(latency_ms)::numeric, 1)", "average decision time (ms)", "ms"),
    "payments": ("count(*)", "payments", "count"),
    "payment_value": ("sum(amount)", "payment value", "money"),
}
# phrases are checked in order; the first match wins
METRIC_PHRASES = [
    (r"\b(miss|missed|slipped|got through|undetected|let through)\b", "fraud_value_missed"),
    (r"\bblock(ed)?\b.*\b(good|genuine|legit|real) customers?\b|\b(good|genuine|legit) customers?\b.*\bblock", "customers_blocked"),
    (r"\bfalse (alarm|alert|positive)s?\b", "false_alerts"),
    (r"\bblock(ed)?\b", "fraud_value_blocked"),
    (r"\b(recall|catch rate|detection rate|share of fraud|percentage of fraud|how much of the fraud)\b", "recall"),
    (r"\b(caught|catch|stopped|prevented|saved|detected)\b", "fraud_value_caught"),
    (r"\bprecision|accurate|accuracy\b", "precision"),
    (r"\b(latency|how fast|speed|response time|milliseconds|ms)\b", "p99_latency"),
    (r"\balerts?|flagged|flags\b", "alerts"),
    (r"\bhow many fraud|number of fraud|fraudulent payments\b", "fraud_payments"),
    (r"\bfraud (value|losses?|amount)|lost to fraud|how much fraud\b", "fraud_value"),
    (r"\b(volume|how many payments|number of payments|payments)\b", "payments"),
]
DIMENSIONS = {
    "model_version": (r"\b(by|per|each|for every|across) (model|model version|version)s?\b|\bmodels?\b.*\bcompare|compare.*\bmodels?\b", "model_version"),
    "typology": (r"\b(by|per|each|which) (fraud )?(pattern|typology|type of fraud|scheme)s?\b|\bpatterns?\b", "typology"),
    "type": (r"\b(by|per|each) (payment |transaction )?type\b|\bwhich (payment |transaction )?types?\b", "type"),
    "minute": (r"\b(over time|per minute|by minute|trend|timeline|each minute)\b", "minute"),
    "decision": (r"\b(by|per) decision\b", "decision"),
}
TYPES = {"transfer": "TRANSFER", "cash out": "CASH_OUT", "cash-out": "CASH_OUT", "cashout": "CASH_OUT",
         "cash in": "CASH_IN", "payment": "PAYMENT", "debit": "DEBIT"}


@dataclass
class Plan:
    intent: str
    sql: str
    metric: str | None = None
    dims: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def plan(question: str, models: list[str] | None = None) -> Plan:
    q = question.lower().strip()
    models = models or []

    m = re.search(r"\bp\d{6,}\b", q)
    if m and re.search(r"\bwhy|explain|reason\b", q):
        pid = m.group(0).upper()
        return Plan("explain_payment", f"SELECT * FROM mart.alert_queue WHERE payment_id = '{pid}'", notes=[pid])
    if re.search(r"\b(riskiest|top|highest|worst|open)\b.*\b(alerts?|payments?|cases?)\b|\bwork ?queue\b|\balert queue\b", q):
        n = int(re.search(r"\b(\d{1,3})\b", q).group(1)) if re.search(r"\b(\d{1,3})\b", q) else 10
        status = "WHERE status = 'open' " if "open" in q else ""
        return Plan("alert_queue", f"SELECT payment_id, event_ts, type, amount, score, decision, status FROM mart.alert_queue "
                                   f"{status}ORDER BY score DESC, amount DESC LIMIT {min(n, 50)}")
    if re.search(r"\b(retrain\w*|promot\w*|which model|model history|models? (are|is) live|drift\w*)\b", q):
        return Plan("models", "SELECT version, created_ts, status, reason, git_commit, previous_pr_auc, pr_auc, "
                              "previous_recall, recall FROM mart.models ORDER BY created_ts")

    metric = next((name for pat, name in METRIC_PHRASES if re.search(pat, q)), "fraud_value_caught")
    dims = [name for name, (pat, _) in DIMENSIONS.items() if re.search(pat, q)]
    where, notes = [], []
    for word, t in TYPES.items():
        if re.search(rf"\b{word}s?\b", q) and not re.search(r"\b(by|per|each) (payment |transaction )?type", q):
            where.append(f"type = '{t}'")
            notes.append(f"only {t} payments")
            break
    m = re.search(r"\b(?:last|past|previous)\s+(\d+)\s*(minute|min|hour|hr)s?\b", q)
    if m:
        mins = int(m.group(1)) * (60 if m.group(2).startswith("h") else 1)
        where.append(f"event_ts >= (SELECT max(event_ts) FROM mart.payment_decisions) - interval '{mins} minutes'")
        notes.append(f"last {mins} minutes")
    for v in models:
        if v.lower() in q or v.split("-")[0].lower() in re.findall(r"\bv\d+\b", q):
            where.append(f"model_version = '{v}'")
            notes.append(f"model {v}")
            break
    else:
        if re.search(r"\b(new|latest|current|retrained)\b (model|version)", q) and models:
            where.append(f"model_version = '{models[-1]}'")
            notes.append(f"model {models[-1]}")
        elif re.search(r"\b(old|original|baseline|first|previous)\b (model|version)", q) and models:
            where.append(f"model_version = '{models[0]}'")
            notes.append(f"model {models[0]}")

    expr, label, _ = METRICS[metric]
    cols = [DIMENSIONS[d][1] for d in dims]
    select = ", ".join(cols + [f"{expr} AS {metric}"])
    sql = f"SELECT {select} FROM mart.payment_decisions"
    if where:
        sql += " WHERE " + " AND ".join(where)
    if cols:
        sql += " GROUP BY " + ", ".join(cols) + " ORDER BY " + ", ".join(cols)
    return Plan("metric", sql, metric=metric, dims=dims, notes=notes)


def _fmt(v, kind: str) -> str:
    if v is None:
        return "n/a"
    v = float(v)
    if kind == "money":
        return f"{v:,.0f}"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "ms":
        return f"{v:,.1f} ms"
    return f"{v:,.0f}"


def summarise(p: Plan, columns: list[str], rows: list[tuple]) -> str:
    if not rows:
        return "No matching payments yet."
    if p.intent == "alert_queue":
        top = rows[0]
        return f"{len(rows)} alerts, riskiest first. The top one is {top[0]} ({top[2]} of {float(top[3]):,.0f}) with a risk score of {float(top[4]):.3f}."
    if p.intent == "models":
        live = [r for r in rows if r[2] == "champion"]
        promoted = [r for r in rows if r[2] in ("champion", "retired") and r[4]]
        s = f"{len(rows)} model(s) on record; {live[-1][0] if live else 'none'} is live."
        if promoted:
            r = promoted[-1]
            s += f" The last promotion ({r[0]}) was committed to Git as {str(r[4])[:7]}: {r[3]}."
        return s
    if p.intent == "explain_payment":
        r = dict(zip(columns, rows[0]))
        return f"{r['payment_id']} was given a risk score of {float(r['score']):.3f} and sent to {r['decision']}; status: {r['status']}."
    _, label, kind = METRICS[p.metric]
    scope = f" ({', '.join(p.notes)})" if p.notes else ""
    if not p.dims:
        return f"The {label}{scope} is {_fmt(rows[0][-1], kind)}."
    ranked = sorted(rows, key=lambda r: float(r[-1] or 0), reverse=True)
    best = ranked[0]
    dim_txt = " / ".join(str(x) for x in best[:-1])
    return (f"{label.capitalize()}{scope} by {', '.join(d.replace('_', ' ') for d in p.dims)}: "
            f"highest is {dim_txt} at {_fmt(best[-1], kind)} across {len(rows)} groups.")


# --- optional LLM engine ----------------------------------------------------------------------
SCHEMA_DOC = """PostgreSQL views in schema mart (read-only):
mart.payment_decisions(payment_id, event_ts timestamptz, minute, type text one of CASH_IN/CASH_OUT/DEBIT/PAYMENT/TRANSFER,
  amount numeric, orig, dest, model_version, score float 0-1, decision text approve/review/block, latency_ms,
  model_latency_ms, is_fraud boolean (null until confirmed), typology text (legit/account_takeover/mule_network/unknown),
  incident_id, is_labelled boolean)
mart.fraud_by_minute(minute, model_version, payments, payment_value, alerts, fraud_payments, fraud_caught, fraud_value,
  fraud_value_blocked, fraud_value_caught, fraud_value_missed, false_alerts, good_customers_blocked)
mart.model_performance(model_version, first_payment, last_payment, payments, fraud_payments, alert_rate, recall,
  precision, value_recall, false_positive_rate, p50_latency_ms, p99_latency_ms)
mart.typology_performance(model_version, typology, fraud_payments, caught, recall, fraud_value, value_missed)
mart.alert_queue(payment_id, event_ts, type, amount, orig, dest, model_version, score, decision, status)
mart.latency_by_minute(minute, payments, p50_ms, p95_ms, p99_ms, model_p99_ms)
mart.models(version, created_ts, status, reason, git_commit, pr_auc, recall, previous_pr_auc, previous_recall)
mart.drift_checks(check_ts, model_version, window_payments, window_frauds, recall, precision, alert_rate, score_psi, action)
"Caught" means decision is review or block. Fraud is only known once is_fraud is not null."""


def llm_sql(question: str) -> tuple[str, str] | None:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    import httpx
    prompt = (f"{SCHEMA_DOC}\n\nWrite one PostgreSQL SELECT query over these views that answers the question below. "
              f"Reply with JSON only: {{\"sql\": ..., \"explanation\": one sentence}}.\n\nQuestion: {question}")
    r = httpx.post("https://api.anthropic.com/v1/messages", timeout=30,
                   headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                   json={"model": os.getenv("ANALYST_MODEL", "claude-sonnet-5-5"), "max_tokens": 600,
                         "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    text = r.json()["content"][0]["text"]
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    out = json.loads(m.group(0))
    return out["sql"], out.get("explanation", "")
