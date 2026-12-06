"""Drift monitor: checks the live model against confirmed outcomes and starts retraining.

Every check looks at recently confirmed payments decided by the model that is live now. If it is
catching clearly less fraud than it did on its validation data (fraudsters have changed tactics),
the monitor starts a training Job from the trainer's CronJob template. Training is never started
twice at once, and there is a cooldown between retrains.
"""
from __future__ import annotations

import os
import time

import httpx
import numpy as np
from kubernetes import client, config
from prometheus_client import Gauge, start_http_server

from fraud import model as M
from fraud import runtime

SCORER = os.getenv("SCORER_URL", "http://scorer.fraud.svc.cluster.local:8000")
NAMESPACE = os.getenv("NAMESPACE", "fraud")
CHECK_S = float(os.getenv("CHECK_SECONDS", "20"))
WINDOW_S = float(os.getenv("WINDOW_SECONDS", "240"))
MIN_FRAUDS = int(os.getenv("MIN_FRAUDS", "25"))
RECALL_DROP = float(os.getenv("RECALL_DROP", "0.25"))
COOLDOWN_S = float(os.getenv("COOLDOWN_SECONDS", "480"))
SUSTAINED = int(os.getenv("SUSTAINED_CHECKS", "3"))  # drift must persist this many checks in a row

g_recall = Gauge("fraud_model_recall", "Share of confirmed fraud the live model flagged (recent window)")
g_precision = Gauge("fraud_model_precision", "Share of flagged payments that were fraud (recent window)")
g_psi = Gauge("fraud_score_psi", "Score stability index against training time")
g_retrains = Gauge("fraud_retrains_started", "Retraining jobs started by the monitor")

WINDOW_SQL = """
SELECT s.score, s.decision, o.is_fraud
FROM ml.scores s JOIN raw.outcomes o USING (payment_id) JOIN raw.payments p USING (payment_id)
WHERE s.model_version = %s AND NOT p.is_backfill
  AND p.event_ts >= (SELECT max(p2.event_ts) FROM raw.payments p2 JOIN raw.outcomes o2 USING (payment_id)) - make_interval(secs => %s)
"""


def start_training(batch: client.BatchV1Api, reason: str) -> str:
    cj = batch.read_namespaced_cron_job("trainer", NAMESPACE)
    name = f"trainer-{int(time.time())}"
    job = client.V1Job(
        metadata=client.V1ObjectMeta(name=name, labels={"app": "trainer", "started-by": "drift-monitor"},
                                     annotations={"fraud/reason": reason[:250]}),
        spec=cj.spec.job_template.spec)
    batch.create_namespaced_job(NAMESPACE, job)
    return name


def training_running(batch: client.BatchV1Api) -> bool:
    jobs = batch.list_namespaced_job(NAMESPACE, label_selector="app=trainer").items
    return any((j.status.active or 0) > 0 for j in jobs)


def note_live(conn, card: dict, previous: str | None):
    """Record which model is live: registers the first champion and retires the one it replaced."""
    import json
    conn.execute(
        """INSERT INTO ml.model_registry (version, status, reason, metrics, card, model_txt)
           VALUES (%s, 'champion', 'deployed from Git', %s, %s, '') ON CONFLICT (version) DO NOTHING""",
        (card["version"], json.dumps({"challenger": card["validation"]}), json.dumps(card)))
    conn.execute("UPDATE ml.model_registry SET status = 'retired' WHERE status = 'champion' AND version <> %s",
                 (card["version"],))
    conn.execute("UPDATE ml.model_registry SET status = 'champion' WHERE version = %s", (card["version"],))
    runtime.record_event(conn, "model_live", version=card["version"], previous=previous)


def main():
    start_http_server(9100)
    config.load_incluster_config()
    batch = client.BatchV1Api()
    conn = runtime.connect()
    http = httpx.Client(base_url=SCORER, timeout=5)
    last_retrain = 0.0
    started = 0
    live_version, seen = None, set()
    streak = 0
    while True:
        time.sleep(CHECK_S)
        try:
            card = http.get("/model").json()
        except httpx.HTTPError:
            continue
        version = card["version"]
        if version not in seen:  # during a rollout old and new pods answer; record each model once
            note_live(conn, card, previous=live_version)
            seen.add(version)
            live_version = version
        rows = conn.execute(WINDOW_SQL, (version, WINDOW_S)).fetchall()
        scores = np.array([r[0] for r in rows])
        flagged = np.array([r[1] != "approve" for r in rows], dtype=bool)
        fraud = np.array([bool(r[2]) for r in rows], dtype=bool)
        n_fraud = int(fraud.sum())
        recall = float(flagged[fraud].mean()) if n_fraud else None
        precision = float(fraud[flagged].mean()) if flagged.any() else None
        alert_rate = float(flagged.mean()) if len(rows) else None
        psi = M.psi(card["score_deciles"], scores) if len(rows) else None
        if recall is not None:
            g_recall.set(recall)
        if precision is not None:
            g_precision.set(precision)
        if psi is not None:
            g_psi.set(psi)

        expected = card["validation"]["recall"]
        action = "ok"
        if n_fraud < MIN_FRAUDS:
            action = "waiting for more confirmed fraud"
        elif recall is not None and recall < expected - RECALL_DROP:
            streak += 1
            if streak < SUSTAINED:
                action = f"drift suspected ({streak}/{SUSTAINED} checks)"
            elif training_running(batch):
                action = "drift: training already running"
            elif time.time() - last_retrain < COOLDOWN_S:
                action = "drift: in cooldown"
            else:
                reason = (f"recall {recall:.2f} vs {expected:.2f} at validation on {n_fraud} confirmed frauds, "
                          f"{SUSTAINED} checks in a row")
                job = start_training(batch, reason)
                last_retrain = time.time()
                started += 1
                g_retrains.set(started)
                action = f"drift: started {job}"
                runtime.record_event(conn, "retrain_started", job=job, model_version=version, reason=reason)
                runtime.log.warning("drift detected, %s", reason)
        else:
            streak = 0
        conn.execute(
            """INSERT INTO ml.drift_checks (model_version, window_payments, window_frauds, recall, precision,
               alert_rate, score_psi, action) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            (version, len(rows), n_fraud, recall, precision, alert_rate, psi, action))


if __name__ == "__main__":
    main()
