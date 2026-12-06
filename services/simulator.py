"""Payment simulator service: streams PaySim-calibrated payments into the `payments` topic.

On start it replays a few minutes of history at full speed (so account histories exist), then
streams in real time. Ground truth goes to the `outcomes` topic, which only the labeler reads,
the way a bank only learns about fraud when the customer reports it.
"""
from __future__ import annotations

import os
import threading
import time

from fastapi import FastAPI, Header, HTTPException
from prometheus_client import Counter, Gauge, make_asgi_app
from pydantic import BaseModel

from fraud import paysim, runtime
from fraud.simulator import SimConfig, Simulator

RATE = float(os.getenv("RATE_PER_S", "60"))
BACKFILL_S = float(os.getenv("BACKFILL_S", "600"))
TOKEN = os.getenv("CONTROL_TOKEN", "")

produced = Counter("sim_payments_total", "Payments produced", ["kind"])
phase_g = Gauge("sim_mule_network_share", "Share of fraud incidents using the new mule-network pattern")

app = FastAPI(title="payment-simulator")
app.mount("/metrics", make_asgi_app())
state = {"phase": "baseline", "backfill_done": False, "produced": 0, "frauds": 0, "started": time.time()}
lock = threading.Lock()
sim: Simulator | None = None


class Phase(BaseModel):
    name: str
    typologies: dict[str, float]


def _emit(prod, p, backfill: bool):
    msg = p.public()
    msg["produced_ts"] = time.time()
    msg["is_backfill"] = backfill
    prod.produce(runtime.TOPIC_PAYMENTS, key=p.orig.encode(), value=runtime.dumps(msg))
    prod.produce(runtime.TOPIC_OUTCOMES, key=p.payment_id.encode(),
                 value=runtime.dumps({**p.outcome(), "event_ts": p.event_ts}))
    state["produced"] += 1
    state["frauds"] += p.is_fraud
    produced.labels("backfill" if backfill else "live").inc()


def loop():
    global sim
    cal = paysim.load()
    start = time.time() - BACKFILL_S
    sim = Simulator(cal, SimConfig(rate_per_s=RATE), start_ts=start)
    prod = runtime.producer()
    with lock:
        for p in sim.run(BACKFILL_S):
            _emit(prod, p, True)
            prod.poll(0)
    prod.flush()
    runtime.log.info("history replayed: %d payments; waiting for the processors to work through it", state["produced"])
    # Live traffic starts once the replayed history is in the warehouse, so live payments never queue behind it.
    try:
        conn = runtime.connect()
        deadline = time.time() + 900
        while time.time() < deadline:
            if conn.execute("SELECT count(*) FROM ml.scores").fetchone()[0] >= state["produced"] * 0.99:
                break
            time.sleep(2)
    except Exception as e:  # never block the stream on the check itself
        runtime.log.warning("could not check the backlog: %s", e)
    with lock:
        sim.now = max(sim.now, time.time())  # resume on the wall clock without a burst of catch-up payments
    state["backfill_done"] = True
    runtime.log.info("streaming live")
    while True:
        time.sleep(0.1)
        with lock:
            for p in sim.run(max(time.time() - sim.now, 0)):
                _emit(prod, p, False)
        prod.poll(0)


@app.on_event("startup")
def _start():
    threading.Thread(target=loop, daemon=True).start()


@app.get("/status")
def status():
    return {**state, "typologies": sim.cfg.typologies if sim else None}


@app.post("/phase")
def set_phase(phase: Phase, x_control_token: str = Header(default="")):
    if not TOKEN or x_control_token != TOKEN:
        raise HTTPException(403, "bad token")
    if sim is None:
        raise HTTPException(503, "not started")
    with lock:
        sim.set_typologies(phase.typologies)
        state["phase"] = phase.name
    phase_g.set(phase.typologies.get("mule_network", 0.0))
    try:
        runtime.record_event(runtime.connect(retries=3), "fraud_pattern_change", name=phase.name, typologies=phase.typologies)
    except Exception as e:  # the timeline is nice to have; never block the stream on it
        runtime.log.warning("could not record event: %s", e)
    return {"ok": True, **state}


@app.get("/health")
def health():
    return {"ok": True, "backfill_done": state["backfill_done"]}
