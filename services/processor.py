"""Stream processor: payment in, features computed, model called, decision stored.

Consumes the `payments` topic, computes real-time features from Redis (shared by every replica),
asks the scoring service for a decision, and writes the payment, its features and the decision
to the warehouse in small batches. Offsets are committed only after the batch is safely written,
and every insert is idempotent, so a crashed processor loses nothing and double-counts nothing.
"""
from __future__ import annotations

import json
import os
import signal
import time

import httpx
import redis
from prometheus_client import Counter, Histogram, start_http_server

from fraud import features, runtime

SCORER = os.getenv("SCORER_URL", "http://scorer.fraud.svc.cluster.local:8000")
BATCH_S = float(os.getenv("BATCH_SECONDS", "1.0"))

e2e = Histogram("processor_decision_seconds", "Payment entering the stream to decision stored",
                buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
handled = Counter("processor_payments_total", "Payments processed", ["decision"])

PAY_SQL = """INSERT INTO raw.payments (payment_id, event_ts, type, amount, orig, dest, orig_balance_before,
             orig_account_days, dest_account_days, is_backfill)
             VALUES (%s, to_timestamp(%s), %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (payment_id) DO NOTHING"""
SCORE_SQL = """INSERT INTO ml.scores (payment_id, model_version, score, decision, features, scored_ts,
               latency_ms, model_latency_ms) VALUES (%s, %s, %s, %s, %s, to_timestamp(%s), %s, %s)
               ON CONFLICT (payment_id) DO NOTHING"""

running = True


def _stop(*_):
    global running
    running = False


def main():
    signal.signal(signal.SIGTERM, _stop)
    start_http_server(9100)
    store = features.RedisStore(redis.Redis.from_url(os.getenv("REDIS_URL", "redis://redis.fraud.svc.cluster.local:6379/0")))
    conn = runtime.connect()
    http = httpx.Client(base_url=SCORER, timeout=5.0)
    cons = runtime.consumer("processor", [runtime.TOPIC_PAYMENTS])
    pays, scores, last_flush = [], [], time.time()
    runtime.log.info("processor started")
    while running:
        msg = cons.poll(0.2)
        if msg is not None and not msg.error():
            p = json.loads(msg.value())
            f = features.compute(p, store)
            for attempt in range(5):
                try:
                    r = http.post("/score", json={"features": f})
                    r.raise_for_status()
                    break
                except httpx.HTTPError:
                    if attempt == 4:
                        raise
                    time.sleep(0.2 * (attempt + 1))
            res = r.json()
            now = time.time()
            took = now - p["produced_ts"]
            if not p.get("is_backfill"):
                e2e.observe(took)
            handled.labels(res["decision"]).inc()
            pays.append((p["payment_id"], p["event_ts"], p["type"], p["amount"], p["orig"], p["dest"],
                         p["orig_balance_before"], p["orig_account_days"], p["dest_account_days"],
                         bool(p.get("is_backfill"))))
            scores.append((p["payment_id"], res["model_version"], res["score"], res["decision"], json.dumps(f),
                           now, took * 1000, res["model_ms"]))
        if (pays and time.time() - last_flush >= BATCH_S) or (pays and not running):
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.executemany(PAY_SQL, pays)
                    cur.executemany(SCORE_SQL, scores)
            cons.commit(asynchronous=False)
            pays, scores, last_flush = [], [], time.time()
    cons.close()


if __name__ == "__main__":
    main()
