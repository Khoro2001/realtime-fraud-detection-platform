"""Real-time features, computed the same way for live scoring and for training.

The stream processor computes these features the moment a payment arrives, from state kept in
Redis (recent activity per account). The same code, with an in-memory store, builds the
training data, so the model is trained on exactly what it will see in production. Features are
also stored with every score, which makes training point-in-time correct: the model never learns
from information that did not exist when the payment was authorised.
"""
from __future__ import annotations

import math
from typing import Protocol

FEATURES = [
    "type_code", "amount_log", "orig_balance_log", "drain_ratio",
    "orig_age_log", "secs_since_orig_last_log",
    "orig_tx_2m", "orig_amount_2m_log", "orig_distinct_dest_2m", "orig_tx_10m",
    "amount_to_orig_avg",
    "dest_is_merchant", "dest_new_for_orig", "dest_age_log",
    "dest_in_2m", "dest_distinct_senders_10m", "dest_in_amount_10m_log",
    "orig_outflow_of_inflow_10m",
]
TYPE_CODE = {"CASH_IN": 0, "CASH_OUT": 1, "DEBIT": 2, "PAYMENT": 3, "TRANSFER": 4}
SHORT, LONG = 120, 600  # seconds (2 and 10 minutes)


class Store(Protocol):
    def window_add(self, key: str, ts: float, member: str, keep_s: float) -> None: ...
    def window(self, key: str, since: float) -> list[str]: ...
    def get_float(self, key: str) -> float | None: ...
    def set_float(self, key: str, value: float) -> None: ...
    def pair_seen(self, key: str) -> bool: ...


class MemoryStore:
    """In-process store used for building training data and in tests."""

    def __init__(self):
        self.windows: dict[str, list[tuple[float, str]]] = {}
        self.values: dict[str, float] = {}
        self.pairs: set[str] = set()

    def window_add(self, key, ts, member, keep_s):
        w = self.windows.setdefault(key, [])
        w.append((ts, member))
        cut = ts - keep_s
        if w[0][0] < cut:
            self.windows[key] = [x for x in w if x[0] >= cut]

    def window(self, key, since):
        return [m for t, m in self.windows.get(key, []) if t >= since]

    def get_float(self, key):
        return self.values.get(key)

    def set_float(self, key, value):
        self.values[key] = value

    def pair_seen(self, key):
        seen = key in self.pairs
        self.pairs.add(key)
        return seen


class RedisStore:
    """Production store: sorted sets for time windows, shared by every stream-processor replica."""

    def __init__(self, client, prefix: str = "f:"):
        self.r, self.p = client, prefix

    def window_add(self, key, ts, member, keep_s):
        k = self.p + key
        pipe = self.r.pipeline()
        pipe.zadd(k, {member: ts})
        pipe.zremrangebyscore(k, "-inf", ts - keep_s)
        pipe.expire(k, int(keep_s) + 60)
        pipe.execute()

    def window(self, key, since):
        return [m.decode() if isinstance(m, bytes) else m
                for m in self.r.zrangebyscore(self.p + key, since, "+inf")]

    def get_float(self, key):
        v = self.r.get(self.p + key)
        return float(v) if v is not None else None

    def set_float(self, key, value):
        self.r.set(self.p + key, value)

    def pair_seen(self, key):
        return not self.r.set(self.p + "pair:" + key, 1, nx=True)


def _log(x: float) -> float:
    return math.log1p(max(x, 0.0))


def compute(p: dict, store: Store) -> dict:
    """Features for payment ``p`` (public fields only), then record it in the store."""
    ts, amount, orig, dest = p["event_ts"], p["amount"], p["orig"], p["dest"]
    bal = p["orig_balance_before"]

    last = store.get_float("last:" + orig)
    o_s = [m.split("|") for m in store.window("o:" + orig, ts - SHORT)]
    o_l = [m.split("|") for m in store.window("o:" + orig, ts - LONG)]
    d_s = [m.split("|") for m in store.window("d:" + dest, ts - SHORT)]
    d_l = [m.split("|") for m in store.window("d:" + dest, ts - LONG)]
    new_pair = not store.pair_seen(orig + ">" + dest)

    o_l_amounts = [float(x[1]) for x in o_l]
    d_l_in = sum(float(x[1]) for x in d_l)
    # money that arrived in this account recently and is now leaving it (mules cash out fast)
    o_in_l = sum(float(m.split("|")[1]) for m in store.window("d:" + orig, ts - LONG))
    out_ratio = amount / o_in_l if o_in_l > 0 and p["type"] in ("CASH_OUT", "TRANSFER") else 0.0

    f = {
        "type_code": TYPE_CODE[p["type"]],
        "amount_log": _log(amount),
        "orig_balance_log": _log(bal),
        "drain_ratio": min(amount / bal, 2.0) if bal > 0 else (1.0 if p["type"] != "CASH_IN" else 0.0),
        "orig_age_log": _log(p["orig_account_days"]),
        "secs_since_orig_last_log": _log(min(ts - last, LONG)) if last is not None else _log(LONG),
        "orig_tx_2m": len(o_s),
        "orig_amount_2m_log": _log(sum(float(x[1]) for x in o_s)),
        "orig_distinct_dest_2m": len({x[2] for x in o_s}),
        "orig_tx_10m": len(o_l),
        "amount_to_orig_avg": amount / (sum(o_l_amounts) / len(o_l_amounts)) if o_l_amounts else 1.0,
        "dest_is_merchant": int(not dest.startswith("C")),
        "dest_new_for_orig": int(new_pair),
        "dest_age_log": _log(p["dest_account_days"]) if p.get("dest_account_days") is not None else _log(3650),
        "dest_in_2m": len(d_s),
        "dest_distinct_senders_10m": len({x[2] for x in d_l}),
        "dest_in_amount_10m_log": _log(d_l_in),
        "orig_outflow_of_inflow_10m": min(out_ratio, 2.0),
    }

    pid = p["payment_id"]
    store.window_add("o:" + orig, ts, f"{pid}|{amount}|{dest}", LONG)
    store.window_add("d:" + dest, ts, f"{pid}|{amount}|{orig}", LONG)
    store.set_float("last:" + orig, ts)
    return f
