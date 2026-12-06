"""The fraud model: training, evaluation, decision thresholds, and per-payment explanations.

LightGBM gradient-boosted trees, saved as LightGBM's plain-text format so the model itself lives
in Git (reviewable, diffable and deployed by Argo CD like any other configuration).

Decisions follow how a fraud team actually works:
* **block**  - score high enough that at least 90% of blocked payments are fraud;
* **review** - the next riskiest payments, up to the investigators' capacity (an alert budget);
* **approve** - everything else.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import FEATURES

PARAMS = dict(objective="binary", learning_rate=0.08, num_leaves=15, min_data_in_leaf=20,
              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, seed=7, deterministic=True, num_threads=2)
ROUNDS = 150
ALERT_BUDGET = 0.02      # investigators can review 2% of payments
BLOCK_PRECISION = 0.90
RECENT_WEIGHT = 3.0


@dataclass
class Model:
    booster: lgb.Booster
    version: str
    block_threshold: float
    review_threshold: float
    card: dict

    def score(self, rows: list[dict] | pd.DataFrame) -> np.ndarray:
        X = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        return self.booster.predict(X[FEATURES].astype(float).to_numpy())

    def decide(self, score: float) -> str:
        if score >= self.block_threshold:
            return "block"
        if score >= self.review_threshold:
            return "review"
        return "approve"

    def explain(self, row: dict, top: int = 5) -> list[dict]:
        """The features that pushed this payment's score up or down most (SHAP values)."""
        X = np.array([[float(row[f]) for f in FEATURES]])
        contrib = self.booster.predict(X, pred_contrib=True)[0][:-1]
        order = np.argsort(-np.abs(contrib))[:top]
        return [{"feature": FEATURES[i], "value": round(float(X[0, i]), 4),
                 "impact": round(float(contrib[i]), 4)} for i in order]

    def to_text(self) -> str:
        return self.booster.model_to_string()

    @staticmethod
    def from_text(model_txt: str, card: dict) -> "Model":
        b = lgb.Booster(model_str=model_txt)
        return Model(b, card["version"], card["thresholds"]["block"], card["thresholds"]["review"], card)


def thresholds(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    # lowest score threshold that keeps the alert rate within the investigators' budget
    review = 1.0
    for t in np.unique(np.round(s, 5))[::-1]:
        if (s >= t).mean() > ALERT_BUDGET:
            break
        review = float(t)
    block = 1.0
    for t in np.unique(np.round(s, 4))[::-1]:
        flagged = s >= t
        if flagged.sum() >= 5 and y[flagged].mean() >= BLOCK_PRECISION:
            block = float(t)
        elif flagged.sum() >= 5:
            break
    return max(block, review), review


def evaluate(y: np.ndarray, s: np.ndarray, amount: np.ndarray, block: float, review: float,
             typology: np.ndarray | None = None) -> dict:
    y = np.asarray(y).astype(int)
    caught = s >= review
    fraud_value = float(amount[y == 1].sum())
    out = {
        "payments": int(len(y)),
        "fraud_payments": int(y.sum()),
        "pr_auc": round(float(average_precision_score(y, s)), 4) if 0 < y.sum() < len(y) else None,
        "roc_auc": round(float(roc_auc_score(y, s)), 4) if 0 < y.sum() < len(y) else None,
        "recall": round(float(caught[y == 1].mean()), 4) if y.sum() else None,
        "precision": round(float(y[caught].mean()), 4) if caught.sum() else None,
        "alert_rate": round(float(caught.mean()), 4),
        "false_positive_rate": round(float(caught[y == 0].mean()), 5) if (y == 0).sum() else None,
        "blocked_recall": round(float((s >= block)[y == 1].mean()), 4) if y.sum() else None,
        "value_recall": round(float(amount[(y == 1) & caught].sum() / fraud_value), 4) if fraud_value else None,
    }
    if typology is not None:
        out["recall_by_typology"] = {
            t: round(float(caught[(typology == t) & (y == 1)].mean()), 4)
            for t in sorted(set(typology[y == 1]))}
    return out


def split(df: pd.DataFrame, recent_frac: float = 1 / 3, valid_frac: float = 0.4, seed: int = 7):
    """Hold out a random 40% of the most recent third of the data, grouped by fraud incident.

    New fraud patterns appear in the newest data, so the model must learn from part of it, and be
    judged on the rest. Whole incidents go to one side, so the model is never tested on payments
    from an attack it has already seen.
    """
    df = df.sort_values("event_ts")
    recent = df["event_ts"] >= df["event_ts"].quantile(1 - recent_frac)
    group = df["incident_id"].fillna(df["payment_id"]) if "incident_id" in df else df["payment_id"]
    rng = np.random.default_rng(seed)
    groups = np.sort(group[recent].unique())
    held = set(rng.choice(groups, size=int(len(groups) * valid_frac), replace=False))
    valid = group.isin(held)
    return df[~valid], df[valid]


def train(df: pd.DataFrame, version: str, trained_on: dict | None = None) -> tuple[Model, dict]:
    """Train, choose thresholds on held-out recent data, and report metrics on it."""
    tr, va = split(df)
    # recent payments count three times as much: fraud patterns move, and the newest data shows where to
    weight = np.where(tr["event_ts"] >= df["event_ts"].quantile(2 / 3), RECENT_WEIGHT, 1.0)
    ds = lgb.Dataset(tr[FEATURES].astype(float).to_numpy(), tr["is_fraud"].to_numpy(), weight=weight,
                     feature_name=FEATURES, free_raw_data=False)
    booster = lgb.train(PARAMS, ds, num_boost_round=ROUNDS)
    s = booster.predict(va[FEATURES].astype(float).to_numpy())
    block, review = thresholds(va["is_fraud"].to_numpy(), s)
    metrics = evaluate(va["is_fraud"].to_numpy(), s, va["amount"].to_numpy(), block, review,
                       va["typology"].to_numpy() if "typology" in va else None)
    # The deployed model is the one trained on the older data, so its thresholds and metrics are honest.
    txt = booster.model_to_string()
    gain = booster.feature_importance("gain")
    card = {
        "version": version,
        "algorithm": "LightGBM gradient-boosted trees",
        "features": FEATURES,
        "thresholds": {"block": round(block, 6), "review": round(review, 6)},
        "policy": {"alert_budget": ALERT_BUDGET, "block_precision_target": BLOCK_PRECISION},
        "training_data": {
            "payments": int(len(df)), "fraud_payments": int(df["is_fraud"].sum()),
            "typologies": sorted(df.loc[df["is_fraud"] == 1, "typology"].unique().tolist()) if "typology" in df else [],
            **(trained_on or {}),
        },
        "validation": metrics,
        "top_features": [FEATURES[i] for i in np.argsort(-gain)[:6]],
        # score deciles on held-out data: the reference for the drift monitor's stability index
        "score_deciles": [round(float(x), 8) for x in np.quantile(s, np.linspace(0.1, 0.9, 9))],
        "sha256": hashlib.sha256(txt.encode()).hexdigest(),
    }
    return Model(booster, version, block, review, card), metrics


def card_json(m: Model) -> str:
    return json.dumps(m.card, indent=2, sort_keys=False) + "\n"


def psi(reference_deciles: list[float], scores: np.ndarray) -> float:
    """Population stability index of live scores against the training-time deciles."""
    if len(scores) == 0:
        return 0.0
    ref = np.asarray(reference_deciles, dtype=float) + np.arange(9) * 1e-12  # keep edges strictly increasing
    edges = np.concatenate([[-np.inf], ref, [np.inf]])
    actual = np.histogram(scores, bins=edges)[0] / len(scores)
    expected = np.full(10, 0.1)
    actual = np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))
