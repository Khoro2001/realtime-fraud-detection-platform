"""End-to-end over a real PostgreSQL: simulate, score, store, label, then query like the services do."""
import json
import os
from pathlib import Path

import psycopg
import pytest

from fraud import analyst
from fraud import features as F
from fraud import model as M
from fraud import paysim
from fraud.simulator import SimConfig, Simulator

ADMIN = os.getenv("TEST_PG_ADMIN")  # e.g. "host=localhost user=postgres password=postgres"
pytestmark = pytest.mark.skipif(not ADMIN, reason="needs TEST_PG_ADMIN")
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def db():
    with psycopg.connect(ADMIN + " dbname=postgres", autocommit=True) as c:
        c.execute("DROP DATABASE IF EXISTS fraud_test WITH (FORCE)")
        c.execute("CREATE DATABASE fraud_test")
    conn = psycopg.connect(ADMIN + " dbname=fraud_test", autocommit=True)
    for f in sorted((ROOT / "sql").glob("*.sql")):
        conn.execute(f.read_text())
    conn.execute("ALTER ROLE analyst PASSWORD 'analyst-test'")

    card = json.loads((ROOT / "deploy/overlays/gate/model/card.json").read_text())
    model = M.Model.from_text((ROOT / "deploy/overlays/gate/model/model.txt").read_text(), card)
    sim = Simulator(paysim.load(), SimConfig(rate_per_s=30, n_clients=4000, fraud_incidents_per_min=20, seed=9),
                    start_ts=1_780_000_000)
    store = F.MemoryStore()
    pays, scores, outs = [], [], []
    for p in sim.run(240):
        d = p.public()
        f = F.compute(d, store)
        s = float(model.score([f])[0])
        pays.append((d["payment_id"], d["event_ts"], d["type"], d["amount"], d["orig"], d["dest"],
                     d["orig_balance_before"], d["orig_account_days"], d["dest_account_days"], False))
        scores.append((d["payment_id"], model.version, s, model.decide(s), json.dumps(f), d["event_ts"] + 0.02, 20.0, 1.0))
        outs.append((p.payment_id, bool(p.is_fraud), p.typology, p.incident_id))
    with conn.cursor() as cur:
        cur.executemany("""INSERT INTO raw.payments VALUES (%s, to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s)""", pays)
        cur.executemany("""INSERT INTO ml.scores VALUES (%s, %s, %s, %s, %s, to_timestamp(%s), %s, %s)""", scores)
        cur.executemany("""INSERT INTO raw.outcomes (payment_id, is_fraud, typology, incident_id) VALUES (%s, %s, %s, %s)""", outs)
    conn.execute("INSERT INTO ml.model_registry (version, status, metrics, card, model_txt) VALUES (%s, 'champion', '{}', %s, '')",
                 (card["version"], json.dumps(card)))
    yield conn
    conn.close()


def test_marts_answer_the_business_questions(db):
    perf = db.execute("SELECT model_version, payments, fraud_payments, recall, alert_rate FROM mart.model_performance").fetchall()
    assert len(perf) == 1 and perf[0][1] > 5000 and perf[0][2] > 50
    assert 0.5 < float(perf[0][3]) <= 1.0
    total = db.execute("SELECT sum(fraud_value_caught + fraud_value_missed) = sum(fraud_value) FROM mart.fraud_by_minute").fetchone()[0]
    assert total
    assert db.execute("SELECT count(*) FROM mart.alert_queue").fetchone()[0] > 0
    assert db.execute("SELECT count(*) FROM mart.latency_by_minute").fetchone()[0] >= 4


def test_analyst_role_is_read_only_and_limited_to_marts(db):
    host = dict(x.split("=") for x in ADMIN.split()).get("host", "localhost")
    with psycopg.connect(f"host={host} dbname=fraud_test user=analyst password=analyst-test") as a:
        assert a.execute("SELECT count(*) FROM mart.models").fetchone()[0] == 1
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            a.execute("SELECT * FROM raw.payments LIMIT 1")
        a.rollback()
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            a.execute("CREATE TABLE mart.x (i int)")


@pytest.mark.parametrize("q", [
    "How much fraud did we miss?", "How much fraud did we catch by fraud pattern?",
    "What share of fraud was caught on transfers in the last 3 minutes?", "How many false alarms per minute?",
    "What is our p99 latency?", "Show me the 5 riskiest open alerts", "When was the model retrained?",
    "How many good customers did we block by payment type?",
])
def test_every_planned_question_runs(db, q):
    p = analyst.plan(q, ["v1-baseline"])
    cur = db.execute(analyst.guard(p.sql))
    rows = cur.fetchall()
    assert analyst.summarise(p, [d.name for d in cur.description], rows)


def test_trainer_reads_point_in_time_features(db, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT))
    from services import trainer
    df = trainer.load_data(db)
    assert list(df.columns[-len(F.FEATURES):]) == F.FEATURES
    assert df.is_fraud.sum() > 50
    ok, why = trainer.decide({"pr_auc": 0.3, "recall": 0.4, "false_positive_rate": 0.01},
                             {"pr_auc": 0.7, "recall": 0.8, "alert_rate": 0.02, "false_positive_rate": 0.01})
    assert ok and "0.300 -> 0.700" in why
    ok, why = trainer.decide({"pr_auc": 0.7, "recall": 0.8, "false_positive_rate": 0.01},
                             {"pr_auc": 0.72, "recall": 0.8, "alert_rate": 0.02, "false_positive_rate": 0.01})
    assert not ok


def test_monitor_window_query(db):
    import sys
    sys.path.insert(0, str(ROOT))
    from services import monitor
    rows = db.execute(monitor.WINDOW_SQL, ("v1-baseline", 120)).fetchall()
    assert len(rows) > 1000


def test_analyst_api_end_to_end(db, monkeypatch):
    from fastapi.testclient import TestClient
    host = dict(x.split("=") for x in ADMIN.split()).get("host", "localhost")
    monkeypatch.setenv("PGHOST", host)
    monkeypatch.setenv("PGDATABASE", "fraud_test")
    monkeypatch.setenv("ANALYST_PASSWORD", "analyst-test")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    import sys
    sys.path.insert(0, str(ROOT))
    from services import analyst_api
    analyst_api._conn = None
    c = TestClient(analyst_api.app)
    a = c.post("/ask", json={"question": "How much fraud did we catch by fraud pattern?"}).json()
    assert a["engine"] == "semantic-planner" and a["rows"] and "fraud value caught" in a["answer"].lower()
    assert c.post("/query", json={"sql": "SELECT * FROM raw.payments"}).status_code == 400
    assert c.post("/query", json={"sql": "SELECT count(*) FROM mart.alert_queue"}).json()["rows"][0][0] > 0


def test_scorer_api(monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("MODEL_DIR", str(ROOT / "deploy/overlays/gate/model"))
    import sys
    sys.path.insert(0, str(ROOT))
    from services import scorer
    c = TestClient(scorer.app)
    f = {k: 0.0 for k in F.FEATURES}
    r = c.post("/score", json={"features": f}).json()
    assert r["decision"] in ("approve", "review", "block") and r["model_version"] == "v1-baseline" and r["model_ms"] < 50
    assert c.post("/score", json={"features": {"amount_log": 1}}).status_code == 422
    assert len(c.post("/explain", json={"features": f}).json()["reasons"]) == 5


def test_trainer_runs_end_to_end_without_git(db, monkeypatch):
    """The trainer reads the warehouse, compares challenger and champion, and registers the result."""
    import sys
    sys.path.insert(0, str(ROOT))
    host = dict(x.split("=") for x in ADMIN.split()).get("host", "localhost")
    db.execute("ALTER ROLE pipeline PASSWORD 'pipeline-test'")
    monkeypatch.setenv("PGHOST", host)
    monkeypatch.setenv("PGDATABASE", "fraud_test")
    monkeypatch.setenv("PIPELINE_PASSWORD", "pipeline-test")
    from services import trainer
    monkeypatch.setattr(trainer, "MODEL_DIR", ROOT / "deploy/overlays/gate/model")
    monkeypatch.setattr(trainer, "TOKEN", "")
    trainer.main()
    row = db.execute("SELECT version, status, reason, card FROM ml.model_registry ORDER BY created_ts DESC LIMIT 1").fetchone()
    assert row[0].startswith("v2-") and row[1] in ("champion", "rejected") and row[2]
    assert row[3]["promotion"]["champion_on_same_data"]["payments"] > 0
    assert db.execute("SELECT count(*) FROM ml.events WHERE kind IN ('model_promoted','model_rejected')").fetchone()[0] == 1
