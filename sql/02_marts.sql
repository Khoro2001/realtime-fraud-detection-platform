-- Business-facing views. The AI analyst and Power BI read only from these.

-- One row per scored live payment, joined to its outcome once known
CREATE OR REPLACE VIEW mart.payment_decisions AS
SELECT p.payment_id, p.event_ts, date_trunc('minute', p.event_ts) AS minute, p.type, p.amount,
       p.orig, p.dest, s.model_version, s.score, s.decision, s.latency_ms, s.model_latency_ms,
       o.is_fraud, coalesce(o.typology, 'unknown') AS typology, o.incident_id,
       (o.payment_id IS NOT NULL) AS is_labelled
FROM raw.payments p
JOIN ml.scores s USING (payment_id)
LEFT JOIN raw.outcomes o USING (payment_id)
WHERE NOT p.is_backfill;

-- Fraud caught versus missed, per minute and model
CREATE OR REPLACE VIEW mart.fraud_by_minute AS
SELECT minute, model_version,
       count(*)                                                       AS payments,
       sum(amount)                                                    AS payment_value,
       count(*) FILTER (WHERE decision <> 'approve')                  AS alerts,
       count(*) FILTER (WHERE is_fraud)                               AS fraud_payments,
       count(*) FILTER (WHERE is_fraud AND decision <> 'approve')     AS fraud_caught,
       coalesce(sum(amount) FILTER (WHERE is_fraud), 0)               AS fraud_value,
       coalesce(sum(amount) FILTER (WHERE is_fraud AND decision = 'block'), 0)   AS fraud_value_blocked,
       coalesce(sum(amount) FILTER (WHERE is_fraud AND decision <> 'approve'), 0) AS fraud_value_caught,
       coalesce(sum(amount) FILTER (WHERE is_fraud AND decision = 'approve'), 0) AS fraud_value_missed,
       count(*) FILTER (WHERE is_fraud = false AND decision <> 'approve') AS false_alerts,
       count(*) FILTER (WHERE is_fraud = false AND decision = 'block')    AS good_customers_blocked
FROM mart.payment_decisions
GROUP BY minute, model_version;

-- How each model version performed on the payments it decided
CREATE OR REPLACE VIEW mart.model_performance AS
SELECT model_version,
       min(event_ts) AS first_payment, max(event_ts) AS last_payment,
       count(*) AS payments,
       count(*) FILTER (WHERE is_fraud) AS fraud_payments,
       round(avg(CASE WHEN decision <> 'approve' THEN 1.0 ELSE 0 END), 4) AS alert_rate,
       round((count(*) FILTER (WHERE is_fraud AND decision <> 'approve'))::numeric
             / nullif(count(*) FILTER (WHERE is_fraud), 0), 4) AS recall,
       round((count(*) FILTER (WHERE is_fraud AND decision <> 'approve'))::numeric
             / nullif(count(*) FILTER (WHERE is_labelled AND decision <> 'approve'), 0), 4) AS precision,
       round((sum(amount) FILTER (WHERE is_fraud AND decision <> 'approve'))
             / nullif(sum(amount) FILTER (WHERE is_fraud), 0), 4) AS value_recall,
       round((count(*) FILTER (WHERE is_fraud = false AND decision <> 'approve'))::numeric
             / nullif(count(*) FILTER (WHERE is_fraud = false), 0), 5) AS false_positive_rate,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p50_latency_ms,
       round(percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p99_latency_ms
FROM mart.payment_decisions
GROUP BY model_version;

-- Performance per fraud pattern and model
CREATE OR REPLACE VIEW mart.typology_performance AS
SELECT model_version, typology,
       count(*) AS fraud_payments,
       count(*) FILTER (WHERE decision <> 'approve') AS caught,
       round(avg(CASE WHEN decision <> 'approve' THEN 1.0 ELSE 0 END), 4) AS recall,
       sum(amount) AS fraud_value,
       coalesce(sum(amount) FILTER (WHERE decision = 'approve'), 0) AS value_missed
FROM mart.payment_decisions
WHERE is_fraud
GROUP BY model_version, typology;

-- The investigators' work queue: open alerts, riskiest first
CREATE OR REPLACE VIEW mart.alert_queue AS
SELECT payment_id, event_ts, type, amount, orig, dest, model_version, round(score::numeric, 4) AS score, decision,
       CASE WHEN NOT is_labelled THEN 'open' WHEN is_fraud THEN 'confirmed fraud' ELSE 'false alarm' END AS status
FROM mart.payment_decisions
WHERE decision <> 'approve';

-- Latency per minute
CREATE OR REPLACE VIEW mart.latency_by_minute AS
SELECT minute, count(*) AS payments,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p50_ms,
       round(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p95_ms,
       round(percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms)::numeric, 2) AS p99_ms,
       round(percentile_cont(0.99) WITHIN GROUP (ORDER BY model_latency_ms)::numeric, 2) AS model_p99_ms
FROM mart.payment_decisions
GROUP BY minute;

-- Model registry without the model bodies
CREATE OR REPLACE VIEW mart.models AS
SELECT version, created_ts, status, reason, git_commit,
       (metrics -> 'challenger' ->> 'pr_auc')::numeric AS pr_auc,
       (metrics -> 'challenger' ->> 'recall')::numeric AS recall,
       (metrics -> 'champion' ->> 'pr_auc')::numeric AS previous_pr_auc,
       (metrics -> 'champion' ->> 'recall')::numeric AS previous_recall
FROM ml.model_registry;

CREATE OR REPLACE VIEW mart.drift_checks AS SELECT * FROM ml.drift_checks;
CREATE OR REPLACE VIEW mart.platform_events AS SELECT * FROM ml.events;

-- Features behind each decision, for the "why was this payment flagged?" explanation
CREATE OR REPLACE VIEW mart.decision_features AS
SELECT payment_id, model_version, features FROM ml.scores;
