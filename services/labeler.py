"""Labeler: releases the truth about each payment late, as fraud reports and chargebacks do.

Fraud is confirmed 30-90 seconds after the payment (standing in for days in real life); a
genuine payment is confirmed once that window has passed without a complaint.
"""
from __future__ import annotations

import heapq
import json
import os
import random
import time

from prometheus_client import Counter, start_http_server

from fraud import runtime

FRAUD_DELAY = (float(os.getenv("FRAUD_DELAY_MIN_S", "30")), float(os.getenv("FRAUD_DELAY_MAX_S", "90")))
LEGIT_DELAY = float(os.getenv("LEGIT_DELAY_S", "90"))
labelled = Counter("labeler_outcomes_total", "Outcomes released", ["is_fraud"])

SQL = """INSERT INTO raw.outcomes (payment_id, is_fraud, typology, incident_id, reported_ts)
         VALUES (%s, %s, %s, %s, now()) ON CONFLICT (payment_id) DO NOTHING"""


def main():
    start_http_server(9100)
    conn = runtime.connect()
    cons = runtime.consumer("labeler", [runtime.TOPIC_OUTCOMES])
    rng = random.Random(11)
    pending: list[tuple[float, int, dict]] = []
    n = 0
    while True:
        msg = cons.poll(0.2)
        if msg is not None and not msg.error():
            o = json.loads(msg.value())
            delay = rng.uniform(*FRAUD_DELAY) if o["is_fraud"] else LEGIT_DELAY
            # the clock starts at the payment, so replayed history is already labelled
            heapq.heappush(pending, (o["event_ts"] + delay, n, o))
            n += 1
        due = []
        now = time.time()
        while pending and pending[0][0] <= now:
            due.append(heapq.heappop(pending)[2])
        if due:
            with conn.cursor() as cur:
                cur.executemany(SQL, [(o["payment_id"], bool(o["is_fraud"]), o["typology"], o["incident_id"]) for o in due])
            for o in due:
                labelled.labels(str(o["is_fraud"])).inc()
        # Offsets are committed only once nothing older is still waiting; on a restart the
        # pending outcomes are read again and the idempotent insert ignores the duplicates.
        if msg is not None and not msg.error() and not pending:
            cons.commit(asynchronous=False)


if __name__ == "__main__":
    main()
