import pytest

from fraud import analyst

MODELS = ["v1-baseline", "v2-202612061200"]


@pytest.mark.parametrize("sql", [
    "DROP TABLE raw.payments",
    "SELECT * FROM raw.payments",
    "SELECT * FROM ml.model_registry",
    "SELECT 1; DROP TABLE mart.models",
    "INSERT INTO mart.models VALUES (1)",
    "SELECT pg_sleep(10)",
    "SELECT pg_read_file('/etc/passwd')",
    "WITH x AS (SELECT * FROM ml.scores) SELECT * FROM x",
    "SELECT * FROM mart.alert_queue a JOIN pg_catalog.pg_authid p ON true",
    "COPY (SELECT 1) TO '/tmp/x'",
    "UPDATE mart.models SET status = 'x'",
])
def test_guard_refuses_anything_but_reading_the_business_views(sql):
    with pytest.raises(analyst.UnsafeQuery):
        analyst.guard(sql)


def test_guard_adds_a_row_limit_and_allows_ctes_over_marts():
    out = analyst.guard("WITH m AS (SELECT * FROM mart.model_performance) SELECT * FROM m")
    assert "LIMIT 200" in out
    assert "LIMIT 5" in analyst.guard("SELECT * FROM mart.models LIMIT 5")
    assert "LIMIT 200" in analyst.guard("SELECT * FROM mart.models LIMIT 100000")


@pytest.mark.parametrize("question, metric, dims", [
    ("How much fraud did we miss in the last 30 minutes?", "fraud_value_missed", []),
    ("How much fraud have we caught by model version?", "fraud_value_caught", ["model_version"]),
    ("What share of fraud does each model catch, by fraud pattern?", "recall", ["model_version", "typology"]),
    ("How many good customers did we block?", "customers_blocked", []),
    ("How many false alarms per minute?", "false_alerts", ["minute"]),
    ("What is our p99 latency?", "p99_latency", []),
    ("How much fraud value was blocked on transfers?", "fraud_value_blocked", []),
])
def test_planner_maps_questions_to_governed_metrics(question, metric, dims):
    p = analyst.plan(question, MODELS)
    assert p.intent == "metric" and p.metric == metric and p.dims == dims
    analyst.guard(p.sql)  # every planned query passes the guard


def test_planner_filters():
    p = analyst.plan("How much fraud did we miss on cash outs with the new model in the last 2 hours?", MODELS)
    assert "type = 'CASH_OUT'" in p.sql and "model_version = 'v2-202612061200'" in p.sql and "120 minutes" in p.sql
    p = analyst.plan("recall of v1?", MODELS)
    assert "model_version = 'v1-baseline'" in p.sql


def test_planner_special_intents():
    assert analyst.plan("Show me the 5 riskiest open alerts", MODELS).intent == "alert_queue"
    assert "LIMIT 5" in analyst.plan("Show me the 5 riskiest open alerts", MODELS).sql
    assert analyst.plan("Why was P0000012345 flagged?", MODELS).intent == "explain_payment"
    assert analyst.plan("When was the model retrained and why?", MODELS).intent == "models"


def test_summaries_read_naturally():
    p = analyst.plan("How much fraud did we miss?", MODELS)
    assert analyst.summarise(p, ["fraud_value_missed"], [(12345.6,)]) == "The fraud value missed is 12,346."
    p = analyst.plan("share of fraud caught by model version", MODELS)
    s = analyst.summarise(p, ["model_version", "recall"], [("v1-baseline", 0.4), ("v2-x", 0.9)])
    assert "v2-x at 90.0%" in s
