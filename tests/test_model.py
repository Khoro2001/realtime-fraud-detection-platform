import numpy as np
import pandas as pd
import pytest

from fraud import features as F
from fraud import model as M
from fraud import paysim
from fraud.simulator import SimConfig, Simulator


@pytest.fixture(scope="module")
def data():
    sim = Simulator(paysim.load(), SimConfig(rate_per_s=40, n_clients=4000, fraud_incidents_per_min=15, seed=5))
    store, rows = F.MemoryStore(), []
    for p in sim.run(600):
        d = p.public()
        rows.append({**d, **F.compute(d, store), **p.outcome()})
    return pd.DataFrame(rows)


def test_split_keeps_incidents_together_and_holds_out_recent_data(data):
    tr, va = M.split(data)
    assert set(tr.payment_id).isdisjoint(va.payment_id)
    inc_tr = set(tr.incident_id.dropna())
    assert inc_tr.isdisjoint(set(va.incident_id.dropna()))
    # validation comes from the most recent third (an incident may have started just before it)
    assert va.event_ts.median() >= data.event_ts.quantile(2 / 3)


def test_training_produces_a_useful_model_and_card(data):
    m, metrics = M.train(data, "v-test")
    assert metrics["pr_auc"] > 0.5 and metrics["recall"] > 0.7
    assert metrics["alert_rate"] <= M.ALERT_BUDGET + 1e-9
    assert m.block_threshold >= m.review_threshold
    card = m.card
    assert card["features"] == F.FEATURES and len(card["score_deciles"]) == 9
    # the model round-trips through its Git text format
    again = M.Model.from_text(m.to_text(), card)
    assert np.allclose(again.score(data.head(50)), m.score(data.head(50)))


def test_decisions_and_explanations(data):
    m, _ = M.train(data, "v-test")
    assert m.decide(1.0) == "block" and m.decide(0.0) == "approve"
    row = data[data.is_fraud == 1].iloc[0][F.FEATURES].to_dict()
    reasons = m.explain(row)
    assert len(reasons) == 5 and {r["feature"] for r in reasons} <= set(F.FEATURES)


def test_psi_detects_a_shift():
    rng = np.random.default_rng(1)
    ref = list(np.quantile(rng.random(5000), np.linspace(0.1, 0.9, 9)))
    assert M.psi(ref, rng.random(5000)) < 0.02
    assert M.psi(ref, rng.random(5000) ** 4) > 0.5
