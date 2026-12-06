"""Mobile-money payment simulator, calibrated from PaySim.

Legitimate traffic follows PaySim's real transaction-type mix, amount distributions, opening
balances and the heavy-tailed activity of clients (a few clients make most of the payments).

Fraud is injected as *incidents*, each a sequence of payments that share a typology:

* ``account_takeover`` - PaySim's own fraud pattern: a fraudster takes over an account, transfers
  the whole balance to a freshly opened mule account, and the mule cashes it out.
* ``mule_network`` - the "new" pattern used to test retraining: the fraudster sends several smaller
  transfers (a slice of the balance each) to recruited money mules, who are established customers
  with normal history, and the mules cash out most of it. Nothing about a single payment looks
  extreme; it only shows in velocity and fan-in.

Every payment carries its ground truth (``is_fraud``, ``typology``), which in the live system is
only released to the warehouse later, the way chargebacks and fraud reports arrive in real life.
"""
from __future__ import annotations

import heapq
import itertools
import math
import random
from dataclasses import asdict, dataclass, field

from .paysim import TYPES, Calibration

MERCHANT_TYPES = {"PAYMENT": "M", "DEBIT": "B", "CASH_IN": "A", "CASH_OUT": "A"}


@dataclass
class Payment:
    payment_id: str
    event_ts: float
    type: str
    amount: float
    orig: str
    dest: str
    orig_balance_before: float
    orig_account_days: float
    dest_account_days: float | None
    is_fraud: int = 0
    typology: str = "legit"
    incident_id: str | None = None

    def public(self) -> dict:
        """The fields a payment processor actually sees at authorisation time."""
        d = asdict(self)
        for k in ("is_fraud", "typology", "incident_id"):
            d.pop(k)
        return d

    def outcome(self) -> dict:
        return {"payment_id": self.payment_id, "is_fraud": self.is_fraud,
                "typology": self.typology, "incident_id": self.incident_id}


@dataclass
class SimConfig:
    rate_per_s: float = 60.0              # payments per second
    n_clients: int = 20_000
    n_merchants: int = 3_000
    n_agents: int = 400
    fraud_incidents_per_min: float = 12.0  # elevated well above real life so a short run has enough fraud to learn from
    typologies: dict[str, float] = field(default_factory=lambda: {"account_takeover": 1.0})
    seed: int = 7


class Simulator:
    def __init__(self, cal: Calibration, cfg: SimConfig, start_ts: float = 0.0):
        self.cal, self.cfg = cal, cfg
        self.rng = random.Random(cfg.seed)
        self.now = start_ts
        self._ids = itertools.count(1)
        self._incidents = itertools.count(1)
        self._pending: list[tuple[float, int, Payment]] = []  # scheduled fraud follow-ups
        self._tiebreak = itertools.count()

        # overall type mix, weighted by how busy each hour is
        mix = {t: 0.0 for t in TYPES}
        for h, w in cal.hourly_volume.items():
            for t in TYPES:
                mix[t] += w * cal.hourly_type_weights[h][t]
        self.types, self.type_w = list(mix), list(mix.values())
        self.lognorm = {t: a.lognormal_params() for t, a in cal.amounts.items()}

        self.clients = [f"C{i:07d}" for i in range(cfg.n_clients)]
        self.balance = {c: self._opening_balance() for c in self.clients}
        # account age in days, as the bank's customer records would hold it
        self.opened = {c: start_ts - self.rng.uniform(30, 2500) * 86400 for c in self.clients}
        acts = [self._activity() for _ in self.clients]
        self.client_cum = list(itertools.accumulate(acts))
        self.merchants = {p: [f"{p}{i:06d}" for i in range(cfg.n_merchants if p == "M" else cfg.n_agents)]
                          for p in set(MERCHANT_TYPES.values())}
        self._fresh_mules = itertools.count(1)
        # recruited mules: ordinary-looking existing customers
        self.recruited = self.rng.sample(self.clients, k=max(20, cfg.n_clients // 400))

    # -- calibration draws ----------------------------------------------------------------
    def _opening_balance(self) -> float:
        # Active wallets only: PaySim's many empty wallets are excluded (a fraudster cannot drain them).
        bins = [b for b in self.cal.balance_bins if b[0] >= 1000]
        r = self.rng.random() * sum(b[2] for b in bins)
        for lo, hi, p in bins:
            r -= p
            if r <= 0:
                return round(self.rng.uniform(lo, hi), 2)
        return round(bins[-1][1], 2)

    def _activity(self) -> float:
        r = self.rng.random() * sum(b[2] for b in self.cal.activity_bins)
        for lo, hi, f in self.cal.activity_bins:
            r -= f
            if r <= 0:
                a, b = min(lo, hi), max(lo, hi)
                return float(self.rng.randint(a, b))
        return 1.0

    def _amount(self, t: str) -> float:
        mu, sigma = self.lognorm[t]
        return round(min(self.rng.lognormvariate(mu, sigma), 10_000_000), 2)

    def _client(self) -> str:
        r = self.rng.random() * self.client_cum[-1]
        lo, hi = 0, len(self.client_cum) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.client_cum[mid] < r:
                lo = mid + 1
            else:
                hi = mid
        return self.clients[lo]

    # -- payments -----------------------------------------------------------------------------
    def _new_payment(self, ts, t, amount, orig, dest, **kw) -> Payment:
        bal = self.balance.get(orig, 0.0)
        age = lambda a: round((ts - self.opened[a]) / 86400, 3) if a in self.opened else None
        p = Payment(f"P{next(self._ids):010d}", round(ts, 3), t, round(amount, 2), orig, dest, round(bal, 2),
                    age(orig), age(dest), **kw)
        if t == "CASH_IN":
            self.balance[orig] = bal + amount
        else:
            self.balance[orig] = max(bal - amount, 0.0)
            if dest.startswith("C"):
                self.balance[dest] = self.balance.get(dest, 0.0) + amount
        return p

    def _legit(self, ts: float) -> Payment:
        t = self.rng.choices(self.types, self.type_w)[0]
        orig = self._client()
        amount = self._amount(t)
        bal = self.balance[orig]
        if t != "CASH_IN" and amount > 0.9 * bal:
            if bal < 500:  # nearly empty wallets top up instead
                t, amount = "CASH_IN", self._amount("CASH_IN")
            else:
                amount = round(bal * self.rng.uniform(0.05, 0.9), 2)
        if t == "TRANSFER":
            if self.rng.random() < 0.01:
                # a genuine payment to a brand-new customer's account
                dest = f"C8{next(self._fresh_mules):06d}"
                self.opened[dest] = ts - self.rng.uniform(0, 5) * 86400
            else:
                dest = self._client()
                while dest == orig:
                    dest = self._client()
            if self.rng.random() < 0.02 and bal > 1000:
                amount = round(bal * self.rng.uniform(0.95, 1.0), 2)  # moving all savings elsewhere
        else:
            pool = self.merchants[MERCHANT_TYPES[t]]
            dest = pool[min(int(self.rng.paretovariate(1.2)) - 1, len(pool) - 1)] if t == "PAYMENT" else self.rng.choice(pool)
        return self._new_payment(ts, t, amount, orig, dest)

    def _schedule(self, ts: float, p_args: tuple, kw: dict):
        heapq.heappush(self._pending, (ts, next(self._tiebreak), (p_args, kw)))

    def _start_incident(self, ts: float):
        typ = self.rng.choices(list(self.cfg.typologies), list(self.cfg.typologies.values()))[0]
        inc = f"I{next(self._incidents):06d}"
        victim = self._client()
        for _ in range(20):
            if self.balance[victim] > 20_000 and victim not in self.recruited:
                break
            victim = self._client()
        else:
            return
        kw = dict(is_fraud=1, typology=typ, incident_id=inc)
        bal = self.balance[victim]
        if typ == "account_takeover":
            if self.rng.random() < 0.7:
                mule = f"C8{next(self._fresh_mules):06d}"
                self.opened[mule] = ts - self.rng.uniform(0, 5) * 86400  # opened days ago for this
            else:
                mule = self.rng.choice(self.clients)  # an older account bought or borrowed for the job
            self._schedule(ts, ("TRANSFER", bal, victim, mule), kw)
            self._schedule(ts + self.rng.uniform(5, 60), ("CASH_OUT", bal, mule, self.rng.choice(self.merchants["A"])), kw)
        elif typ == "mule_network":
            n = self.rng.randint(3, 6)
            mules = self.rng.sample(self.recruited, k=min(self.rng.randint(2, 4), n))
            t0 = ts
            for i in range(n):
                t0 += self.rng.uniform(4, 20)
                frac = self.rng.uniform(0.04, 0.14)
                amt = round(bal * frac, 2)
                mule = mules[i % len(mules)]
                # a slice of whatever the victim holds at that moment
                self._schedule(t0, ("TRANSFER", -frac, victim, mule), kw)
                self._schedule(t0 + self.rng.uniform(10, 90),
                               ("CASH_OUT", round(amt * self.rng.uniform(0.8, 0.95), 2), mule,
                                self.rng.choice(self.merchants["A"])), kw)
        else:
            raise ValueError(typ)

    def set_typologies(self, typologies: dict[str, float]):
        self.cfg.typologies = typologies

    def run(self, seconds: float):
        """Yield payments for the next ``seconds`` of simulated time, in time order."""
        end = self.now + seconds
        next_legit = self.now + self.rng.expovariate(self.cfg.rate_per_s)
        inc_rate = self.cfg.fraud_incidents_per_min / 60
        next_inc = self.now + (self.rng.expovariate(inc_rate) if inc_rate > 0 else math.inf)
        while True:
            nxt_pending = self._pending[0][0] if self._pending else math.inf
            ts = min(next_legit, next_inc, nxt_pending)
            if ts > end:
                break
            self.now = ts
            if ts == nxt_pending:
                _, _, (args, kw) = heapq.heappop(self._pending)
                t, amount, orig, dest = args
                if amount < 0:  # a fraction of the current balance
                    amount = round(-amount * self.balance.get(orig, 0.0), 2)
                amount = min(amount, self.balance.get(orig, 0.0)) if t != "CASH_IN" else amount
                if amount > 0:
                    yield self._new_payment(ts, t, amount, orig, dest, **kw)
            elif ts == next_inc:
                self._start_incident(ts)
                next_inc = ts + self.rng.expovariate(inc_rate)
            else:
                yield self._legit(ts)
                next_legit = ts + self.rng.expovariate(self.cfg.rate_per_s)
        self.now = end
