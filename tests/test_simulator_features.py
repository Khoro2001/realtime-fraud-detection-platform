import fakeredis
import numpy as np
import pytest

from fraud import features as F
from fraud import paysim
from fraud.simulator import SimConfig, Simulator


@pytest.fixture(scope="module")
def cal():
    return paysim.load()


def run(cal, seconds=120, **kw):
    sim = Simulator(cal, SimConfig(rate_per_s=40, n_clients=3000, seed=3, **kw))
    return sim, list(sim.run(seconds))


def test_calibration_is_pinned_and_sane(cal):
    assert set(cal.amounts) == set(paysim.TYPES)
    assert cal.amounts["TRANSFER"].mean > cal.amounts["PAYMENT"].mean  # transfers are the big-ticket type
    assert abs(sum(cal.hourly_volume.values()) - 1) < 1e-9


def test_simulator_is_deterministic(cal):
    _, a = run(cal)
    _, b = run(cal)
    assert [p.payment_id for p in a] == [p.payment_id for p in b]
    assert [p.amount for p in a] == [p.amount for p in b]


def test_payments_are_time_ordered_and_valid(cal):
    _, ps = run(cal)
    ts = [p.event_ts for p in ps]
    assert ts == sorted(ts)
    assert all(p.amount > 0 and p.orig_balance_before >= 0 for p in ps)
    assert {p.type for p in ps} <= set(paysim.TYPES)


def test_account_takeover_drains_then_cashes_out(cal):
    _, ps = run(cal, 300, fraud_incidents_per_min=30)
    by_inc = {}
    for p in ps:
        if p.is_fraud:
            by_inc.setdefault(p.incident_id, []).append(p)
    assert by_inc
    complete = [v for v in by_inc.values() if len(v) == 2]
    assert complete
    for transfer, cashout in complete:
        assert transfer.type == "TRANSFER" and cashout.type == "CASH_OUT"
        assert transfer.dest == cashout.orig  # the mule cashes out what it received
        assert transfer.amount == pytest.approx(transfer.orig_balance_before)


def test_mule_network_uses_recruited_mules_and_smaller_amounts(cal):
    sim, ps = run(cal, 300, fraud_incidents_per_min=30, typologies={"mule_network": 1.0})
    transfers = [p for p in ps if p.typology == "mule_network" and p.type == "TRANSFER"]
    assert transfers
    assert all(p.dest in sim.recruited for p in transfers)
    # each slice is small: nothing like PaySim's full-balance drain
    assert all(p.amount < 0.5 * p.orig_balance_before for p in transfers)
    assert np.median([p.amount / p.orig_balance_before for p in transfers]) < 0.2


def test_public_view_hides_ground_truth(cal):
    _, ps = run(cal, 10)
    d = ps[0].public()
    assert "is_fraud" not in d and "typology" not in d and "incident_id" not in d


def test_memory_and_redis_stores_give_identical_features(cal):
    _, ps = run(cal, 120, fraud_incidents_per_min=20)
    mem = F.MemoryStore()
    red = F.RedisStore(fakeredis.FakeRedis())
    for p in ps:
        a = F.compute(p.public(), mem)
        b = F.compute(p.public(), red)
        assert a.keys() == set(F.FEATURES)
        assert a == pytest.approx(b)


def test_velocity_features_see_a_burst():
    store = F.MemoryStore()
    base = dict(type="TRANSFER", orig="C1", orig_balance_before=1000.0, orig_account_days=100, dest_account_days=50)
    for i in range(4):
        f = F.compute({**base, "payment_id": f"P{i}", "event_ts": 10.0 * i, "amount": 50.0, "dest": f"C{i + 10}"}, store)
    assert f["orig_tx_2m"] == 3 and f["orig_distinct_dest_2m"] == 3 and f["dest_new_for_orig"] == 1
    # outside the 10-minute window the history is forgotten
    f = F.compute({**base, "payment_id": "P9", "event_ts": 2000.0, "amount": 50.0, "dest": "C10"}, store)
    assert f["orig_tx_10m"] == 0 and f["dest_new_for_orig"] == 0
    assert np.isfinite(list(f.values())).all()
