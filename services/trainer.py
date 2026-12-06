"""Trainer: builds a challenger model, compares it with the champion, and promotes it through Git.

1. Loads every confirmed payment with the exact features it was scored on.
2. Trains a challenger and evaluates it and the live champion on the same held-out payments.
3. Promotes the challenger only if it is clearly better at catching fraud without flooding
   investigators or blocking more good customers.
4. Promotion is a Git commit of the model and its model card to the deployment repository.
   Argo CD sees the commit and rolls the scoring service. Git is the record of every model
   that has ever been live, and rolling back a model is reverting a commit.
"""
from __future__ import annotations

import base64
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

from fraud import model as M
from fraud import runtime
from fraud.features import FEATURES

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/model"))
REPO = os.getenv("GITOPS_REPO", "")          # owner/name
BRANCH = os.getenv("GITOPS_BRANCH", "")
PATH = os.getenv("GITOPS_PATH", "")          # folder holding model.txt and card.json
TOKEN = os.getenv("GITOPS_TOKEN", "")
MIN_PR_AUC_GAIN = float(os.getenv("MIN_PR_AUC_GAIN", "0.05"))

DATA_SQL = """
SELECT p.payment_id, extract(epoch FROM p.event_ts)::float8 AS event_ts, p.amount::float AS amount,
       s.features, o.is_fraud::int AS is_fraud, o.typology, o.incident_id
FROM raw.payments p JOIN ml.scores s USING (payment_id) JOIN raw.outcomes o USING (payment_id)
"""


def load_data(conn) -> pd.DataFrame:
    rows = conn.execute(DATA_SQL).fetchall()
    df = pd.DataFrame(rows, columns=["payment_id", "event_ts", "amount", "features", "is_fraud", "typology", "incident_id"])
    feats = pd.DataFrame(list(df.pop("features")))
    return pd.concat([df.reset_index(drop=True), feats[FEATURES]], axis=1)


def decide(champ: dict, chall: dict) -> tuple[bool, str]:
    if chall["pr_auc"] < champ["pr_auc"] + MIN_PR_AUC_GAIN:
        return False, f"PR-AUC {chall['pr_auc']:.3f} is not at least {MIN_PR_AUC_GAIN} above the champion's {champ['pr_auc']:.3f}"
    if chall["recall"] < champ["recall"]:
        return False, f"catches less fraud ({chall['recall']:.2f} vs {champ['recall']:.2f})"
    if chall["alert_rate"] > M.ALERT_BUDGET * 1.25:
        return False, f"alert rate {chall['alert_rate']:.3f} is over the investigators' budget"
    if chall["false_positive_rate"] > champ["false_positive_rate"] * 1.5 + 0.005:
        return False, "would flag too many genuine customers"
    return True, (f"PR-AUC {champ['pr_auc']:.3f} -> {chall['pr_auc']:.3f}, "
                  f"recall {champ['recall']:.2f} -> {chall['recall']:.2f}")


def git_commit(files: dict[str, str], message: str) -> str:
    """One atomic commit of several files through the GitHub Git Data API."""
    api = httpx.Client(base_url=f"https://api.github.com/repos/{REPO}", timeout=30,
                       headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"})
    ref = api.get(f"/git/ref/heads/{BRANCH}").raise_for_status().json()
    base = api.get(f"/git/commits/{ref['object']['sha']}").raise_for_status().json()
    tree = []
    for path, content in files.items():
        blob = api.post("/git/blobs", json={"content": base64.b64encode(content.encode()).decode(),
                                            "encoding": "base64"}).raise_for_status().json()
        tree.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})
    new_tree = api.post("/git/trees", json={"base_tree": base["tree"]["sha"], "tree": tree}).raise_for_status().json()
    who = {"name": "Khoro2001", "email": "Khoro2001@users.noreply.github.com",
           "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    commit = api.post("/git/commits", json={"message": message, "tree": new_tree["sha"],
                                            "parents": [ref["object"]["sha"]], "author": who,
                                            "committer": who}).raise_for_status().json()
    api.patch(f"/git/refs/heads/{BRANCH}", json={"sha": commit["sha"]}).raise_for_status()
    return commit["sha"]


def main():
    conn = runtime.connect()
    champion_card = json.loads((MODEL_DIR / "card.json").read_text())
    champion = M.Model.from_text((MODEL_DIR / "model.txt").read_text(), champion_card)
    df = load_data(conn)
    runtime.log.info("training on %d confirmed payments (%d fraud)", len(df), int(df.is_fraud.sum()))

    n = conn.execute("SELECT count(*) FROM ml.model_registry").fetchone()[0]
    version = f"v{n + 1}-{datetime.now(timezone.utc):%Y%m%d%H%M}"
    t0 = time.time()
    challenger, chall_metrics = M.train(df, version, trained_on={
        "from": datetime.fromtimestamp(df.event_ts.min(), timezone.utc).isoformat(timespec="seconds"),
        "to": datetime.fromtimestamp(df.event_ts.max(), timezone.utc).isoformat(timespec="seconds"),
        "previous_model": champion.version})
    # the champion, judged on exactly the same held-out payments and with its own thresholds
    _, va = M.split(df)
    s = champion.score(va)
    champ_metrics = M.evaluate(va.is_fraud.to_numpy(), s, va.amount.to_numpy(), champion.block_threshold,
                               champion.review_threshold, va.typology.to_numpy())
    promote, reason = decide(champ_metrics, chall_metrics)
    challenger.card["promotion"] = {"decision": "promoted" if promote else "rejected", "reason": reason,
                                    "champion_on_same_data": champ_metrics,
                                    "training_seconds": round(time.time() - t0, 1)}
    runtime.log.info("%s: %s", "PROMOTE" if promote else "REJECT", reason)

    commit = None
    if promote and TOKEN and REPO and BRANCH:
        commit = git_commit({f"{PATH}/model.txt": challenger.to_text(), f"{PATH}/card.json": M.card_json(challenger)},
                            f"Promote fraud model {version}: {reason}")
        runtime.log.info("committed %s to %s@%s", commit[:10], REPO, BRANCH)
    conn.execute(
        """INSERT INTO ml.model_registry (version, status, reason, metrics, card, model_txt, git_commit)
           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
        (version, "champion" if promote else "rejected", reason,
         json.dumps({"challenger": chall_metrics, "champion": champ_metrics, "champion_version": champion.version}),
         json.dumps(challenger.card), challenger.to_text(), commit))
    runtime.record_event(conn, "model_promoted" if promote else "model_rejected", version=version,
                         reason=reason, git_commit=commit, previous=champion.version)


if __name__ == "__main__":
    main()
