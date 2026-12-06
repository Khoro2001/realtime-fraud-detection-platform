"""Model-serving API: scores a payment's features in a few milliseconds.

The model and its card are mounted from a ConfigMap that Argo CD manages from Git, so the model
that is live is always the one committed in the repository. A new model in Git means a new
ConfigMap, which rolls the scoring pods one at a time with no downtime.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel

from fraud.features import FEATURES
from fraud.model import Model

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/model"))

card = json.loads((MODEL_DIR / "card.json").read_text())
model = Model.from_text((MODEL_DIR / "model.txt").read_text(), card)
# warm-up so the first real payment does not pay for lazy initialisation
model.score([{f: 0.0 for f in FEATURES}])

app = FastAPI(title="fraud-scorer")
app.mount("/metrics", make_asgi_app())
latency = Histogram("scorer_seconds", "Time to score one payment",
                    buckets=(0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1))
decisions = Counter("scorer_decisions_total", "Decisions", ["decision", "model_version"])
info = Gauge("scorer_model_info", "Model being served", ["model_version", "sha256"])
info.labels(model.version, card["sha256"][:12]).set(1)


class Features(BaseModel):
    features: dict[str, float]


@app.post("/score")
def score(req: Features):
    t0 = time.perf_counter()
    missing = [f for f in FEATURES if f not in req.features]
    if missing:
        raise HTTPException(422, f"missing features: {missing}")
    s = float(model.score([req.features])[0])
    d = model.decide(s)
    took = time.perf_counter() - t0
    latency.observe(took)
    decisions.labels(d, model.version).inc()
    return {"score": s, "decision": d, "model_version": model.version, "model_ms": took * 1000}


@app.post("/explain")
def explain(req: Features):
    s = float(model.score([req.features])[0])
    return {"score": s, "decision": model.decide(s), "model_version": model.version,
            "reasons": model.explain(req.features)}


@app.get("/model")
def model_card():
    return card


@app.get("/health")
def health():
    return {"ok": True, "model_version": model.version}
