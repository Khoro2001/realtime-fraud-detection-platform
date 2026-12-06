-- Fraud warehouse: every payment, the decision taken on it in real time, and what really happened.
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS mart;

-- Payments as the processor received them (only what is known at authorisation time)
CREATE TABLE IF NOT EXISTS raw.payments (
    payment_id          text PRIMARY KEY,
    event_ts            timestamptz NOT NULL,
    type                text NOT NULL CHECK (type IN ('CASH_IN','CASH_OUT','DEBIT','PAYMENT','TRANSFER')),
    amount              numeric(14,2) NOT NULL CHECK (amount >= 0),
    orig                text NOT NULL,
    dest                text NOT NULL,
    orig_balance_before numeric(14,2) NOT NULL,
    orig_account_days   numeric(10,3),
    dest_account_days   numeric(10,3),
    is_backfill         boolean NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS payments_event_ts_brin ON raw.payments USING brin (event_ts);

-- Confirmed outcomes: fraud reports and chargebacks arrive later than the payment
CREATE TABLE IF NOT EXISTS raw.outcomes (
    payment_id  text PRIMARY KEY,
    is_fraud    boolean NOT NULL,
    typology    text NOT NULL,
    incident_id text,
    reported_ts timestamptz NOT NULL DEFAULT now()
);

-- The real-time decision, with the exact features the model saw (point-in-time correct training data)
CREATE TABLE IF NOT EXISTS ml.scores (
    payment_id      text PRIMARY KEY,
    model_version   text NOT NULL,
    score           double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    decision        text NOT NULL CHECK (decision IN ('approve','review','block')),
    features        jsonb NOT NULL,
    scored_ts       timestamptz NOT NULL,
    latency_ms      double precision NOT NULL,   -- from the payment entering the stream to the decision
    model_latency_ms double precision NOT NULL   -- time spent inside the scoring service
);
CREATE INDEX IF NOT EXISTS scores_scored_ts_brin ON ml.scores USING brin (scored_ts);

-- Every model ever trained, including the ones that were not promoted
CREATE TABLE IF NOT EXISTS ml.model_registry (
    version       text PRIMARY KEY,
    created_ts    timestamptz NOT NULL DEFAULT now(),
    status        text NOT NULL CHECK (status IN ('champion','challenger','rejected','retired')),
    reason        text,
    metrics       jsonb NOT NULL,
    card          jsonb NOT NULL,
    model_txt     text NOT NULL,
    git_commit    text
);

-- What the drift monitor saw on each check, and what it did about it
CREATE TABLE IF NOT EXISTS ml.drift_checks (
    check_ts        timestamptz PRIMARY KEY DEFAULT now(),
    model_version   text NOT NULL,
    window_payments integer NOT NULL,
    window_frauds   integer NOT NULL,
    recall          double precision,
    precision       double precision,
    alert_rate      double precision,
    score_psi       double precision,
    action          text NOT NULL
);

-- Platform events for the timeline (phase changes, retrains, promotions, rollouts)
CREATE TABLE IF NOT EXISTS ml.events (
    event_ts  timestamptz NOT NULL DEFAULT now(),
    kind      text NOT NULL,
    detail    jsonb NOT NULL DEFAULT '{}'
);
