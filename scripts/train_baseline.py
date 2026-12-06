"""Train the first production model (v1) on simulated history with PaySim's own fraud pattern only.

The run is deterministic (fixed seeds), so the committed baseline can be rebuilt exactly.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fraud import features as F  # noqa: E402
from fraud import model as M  # noqa: E402
from fraud import paysim  # noqa: E402
from fraud.simulator import SimConfig, Simulator  # noqa: E402

WARMUP_S, HISTORY_S = 600, 1800
OUT = [Path("deploy/overlays/gate/model"), Path("deploy/overlays/production/model")]


def main():
    sim = Simulator(paysim.load(), SimConfig(rate_per_s=60, seed=2024))
    store = F.MemoryStore()
    rows = []
    for p in sim.run(WARMUP_S + HISTORY_S):
        d = p.public()
        f = F.compute(d, store)
        if p.event_ts >= WARMUP_S:  # the first minutes only build up account history
            rows.append({**d, **f, **p.outcome()})
    df = pd.DataFrame(rows)
    model, metrics = M.train(df, "v1-baseline", trained_on={"source": "simulated history, PaySim fraud pattern only"})
    print(metrics)
    for out in OUT:
        out.mkdir(parents=True, exist_ok=True)
        (out / "model.txt").write_text(model.to_text())
        (out / "card.json").write_text(M.card_json(model))


if __name__ == "__main__":
    main()
