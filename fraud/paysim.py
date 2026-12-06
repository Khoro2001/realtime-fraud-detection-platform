"""Calibration from PaySim, the public mobile-money fraud simulator.

PaySim's authors published the aggregated statistics they extracted from one month of real
mobile-money logs (counts and amounts per transaction type and hour, client profiles and
opening balances). The payment simulator in this project draws from those statistics, so the
traffic has the shape of a real mobile-money service without using any real customer data.

The files are downloaded from a pinned commit of the PaySim repository and checked against
known SHA-256 hashes, so every run uses exactly the same calibration.
"""
from __future__ import annotations

import csv
import hashlib
import io
import math
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

PAYSIM_COMMIT = "d1feae8327ff2317771f3658f14d214cbf897dab"
BASE_URL = f"https://raw.githubusercontent.com/EdgarLopezPhD/PaySim/{PAYSIM_COMMIT}/paramFiles/"
FILES = {
    "aggregatedTransactions.csv": "35dd1a14f0b7832be792f1b501c0bbdbd12323f564423856a26306e010cee318",
    "initialBalancesDistribution.csv": "a76247de2bfdb1e7aa1a6fd2f3cf20858d4fb1ef29a2795153f08f2364820024",
    "clientsProfiles.csv": "e691026028cf63feb9616dd6fea7d400ac46d97e830d0c48399d680b7c540274",
}
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
DEFAULT_CACHE = Path(__file__).resolve().parent.parent / "data" / "paysim"


def fetch(cache_dir: Path = DEFAULT_CACHE) -> dict[str, str]:
    """Return the calibration files' text, downloading and verifying them if needed."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, sha in FILES.items():
        path = cache_dir / name
        if not path.exists():
            with urllib.request.urlopen(BASE_URL + name, timeout=60) as resp:
                path.write_bytes(resp.read())
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != sha:
            raise ValueError(f"{name}: SHA-256 {digest} does not match the pinned {sha}")
        out[name] = data.decode()
    return out


@dataclass(frozen=True)
class AmountProfile:
    mean: float
    std: float

    def lognormal_params(self) -> tuple[float, float]:
        """Lognormal mu and sigma with the same mean and standard deviation."""
        var = self.std ** 2
        sigma2 = math.log(1 + var / self.mean ** 2)
        return math.log(self.mean) - sigma2 / 2, math.sqrt(sigma2)


@dataclass(frozen=True)
class Calibration:
    hourly_type_weights: dict[int, dict[str, float]]   # hour -> type -> share of that hour's payments
    hourly_volume: dict[int, float]                     # hour -> share of the day's payments
    amounts: dict[str, AmountProfile]                   # type -> amount distribution
    balance_bins: list[tuple[float, float, float]]      # (start, end, probability) for opening balances
    activity_bins: list[tuple[int, int, float]]         # (min, max, share of clients) monthly payments per client


def load(cache_dir: Path = DEFAULT_CACHE) -> Calibration:
    files = fetch(cache_dir)

    counts: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    n = defaultdict(float)
    s = defaultdict(float)
    ss = defaultdict(float)
    for row in csv.DictReader(io.StringIO(files["aggregatedTransactions.csv"])):
        t = row["action"]
        if t not in TYPES:
            continue
        c, mean, std = float(row["count"]), float(row["avg"]), float(row["std"] or 0)
        counts[int(row["hour"])][t] += c
        # pooled mean and variance across all the hourly rows
        n[t] += c
        s[t] += mean * c
        ss[t] += (std ** 2 + mean ** 2) * c

    total = sum(sum(v.values()) for v in counts.values())
    hourly_volume = {h: sum(v.values()) / total for h, v in counts.items()}
    hourly_type_weights = {h: {t: v[t] / sum(v.values()) for t in TYPES} for h, v in counts.items()}
    amounts = {}
    for t in TYPES:
        mean = s[t] / n[t]
        var = max(ss[t] / n[t] - mean ** 2, 1.0)
        amounts[t] = AmountProfile(mean=mean, std=math.sqrt(var))

    balance_bins = []
    for row in csv.DictReader(io.StringIO(files["initialBalancesDistribution.csv"])):
        balance_bins.append((float(row["range_start"]), float(row["range_end"]), float(row["percentage"])))

    activity: dict[tuple[int, int], float] = defaultdict(float)
    for row in csv.DictReader(io.StringIO(files["clientsProfiles.csv"])):
        activity[(int(row["minCount"]), int(row["maxCount"]))] += float(row["freq"])
    activity_bins = [(lo, hi, f) for (lo, hi), f in sorted(activity.items())]

    return Calibration(hourly_type_weights, hourly_volume, amounts, balance_bins, activity_bins)
