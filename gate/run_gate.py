"""Release gate for the fraud platform.

Runs against the platform deployed by Argo CD from a temporary branch, with payments streaming
the whole time. It proves, in order:

1.  the whole platform comes up from Git (Argo CD synced and healthy);
2.  payments are scored in real time (end-to-end and model latency);
3.  the first model catches the fraud pattern it was trained on;
4.  a stream processor can crash mid-stream without losing or double-counting a payment;
5.  when fraudsters switch to a new pattern, the drift monitor notices on its own,
6.  retrains, and promotes a better model by committing it to Git,
7.  Argo CD rolls the new model out with no gap in scoring,
8.  the new model catches the new pattern without flooding investigators;
9.  the AI analyst answers business questions and refuses unsafe SQL;
10. the platform's admission policies refuse unsafe workloads.

Writes evidence/latest.json, appends to evidence/history.jsonl, and exports the warehouse marts
to data/ for the dashboard and Power BI.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psycopg

NS = "fraud"
ROOT = Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "evidence"
DATA = ROOT / "data"
PHASE_A_S = int(os.getenv("PHASE_A_S", "240"))
PHASE_C_S = int(os.getenv("PHASE_C_S", "300"))
DRIFT_TIMEOUT_S = int(os.getenv("DRIFT_TIMEOUT_S", "720"))
CONTROL_TOKEN = os.environ["CONTROL_TOKEN"]
PG_PASSWORD = os.environ["POSTGRES_PASSWORD"]
BRANCH = os.environ["GATE_BRANCH"]
REPO = os.getenv("GITHUB_REPOSITORY", "Khoro2001/realtime-fraud-detection-platform")

checks: list[dict] = []
timeline: list[dict] = []
T0 = time.time()


def log(msg: str):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def mark(event: str, **kw):
    timeline.append({"t": round(time.time() - T0, 1), "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "event": event, **kw})
    log(f"EVENT {event} {kw if kw else ''}")


def check(name: str, ok: bool, detail: str, group: str, **data):
    checks.append({"name": name, "passed": bool(ok), "detail": detail, "group": group, **data})
    log(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")


def kubectl(*args, check_rc=True, capture=True) -> str:
    r = subprocess.run(["kubectl", *args], capture_output=capture, text=True)
    if check_rc and r.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


class PortForwards:
    """kubectl port-forwards to the services; restarted when the pods behind them are replaced."""

    def __init__(self, mapping: dict[str, tuple[int, int]]):
        self.mapping, self.procs = mapping, []

    def start(self):
        for svc, (local, remote) in self.mapping.items():
            self.procs.append(subprocess.Popen(["kubectl", "port-forward", "-n", NS, f"svc/{svc}", f"{local}:{remote}"],
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        time.sleep(3)

    def stop(self):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            p.wait(timeout=10)
        self.procs = []

    def restart(self):
        self.stop()
        self.start()


def wait_for(what: str, fn, timeout: float, every: float = 5.0):
    end = time.time() + timeout
    last = None
    while time.time() < end:
        try:
            last = fn()
            if last:
                return last
        except Exception as e:  # services may still be starting
            last = e
        time.sleep(every)
    raise TimeoutError(f"timed out waiting for {what} (last: {last})")


def app_status() -> dict:
    return json.loads(kubectl("get", "application", "fraud-platform", "-n", "argocd", "-o", "json"))["status"]


def q(conn, sql, *args):
    return conn.execute(sql, args).fetchall()


def export(conn):
    DATA.mkdir(exist_ok=True)
    tables = {
        "payment_decisions": "SELECT payment_id, event_ts, minute, type, amount, model_version, round(score::numeric, 6) AS score, "
                             "decision, round(latency_ms::numeric, 2) AS latency_ms, is_fraud, typology FROM mart.payment_decisions ORDER BY event_ts",
        "fraud_by_minute": "SELECT * FROM mart.fraud_by_minute ORDER BY minute, model_version",
        "model_performance": "SELECT * FROM mart.model_performance ORDER BY first_payment",
        "typology_performance": "SELECT * FROM mart.typology_performance ORDER BY model_version, typology",
        "latency_by_minute": "SELECT * FROM mart.latency_by_minute ORDER BY minute",
        "models": "SELECT * FROM mart.models ORDER BY created_ts",
        "drift_checks": "SELECT * FROM mart.drift_checks ORDER BY check_ts",
        "platform_events": "SELECT event_ts, kind, detail::text AS detail FROM mart.platform_events ORDER BY event_ts",
        "alert_queue_sample": "SELECT * FROM mart.alert_queue ORDER BY score DESC LIMIT 200",
    }
    for name, sql in tables.items():
        cur = conn.execute(sql)
        with open(DATA / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([d.name for d in cur.description])
            for r in cur:
                w.writerow(["" if v is None else str(v).lower() if isinstance(v, bool)
                            else v.isoformat() if hasattr(v, "isoformat") else v for v in r])


def main():
    EVIDENCE.mkdir(exist_ok=True)
    (EVIDENCE / "promoted_model.txt").unlink(missing_ok=True)
    result = {"started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "commit": os.getenv("GITHUB_SHA", "local")[:12], "branch": BRANCH}

    # 1. Platform from Git ------------------------------------------------------------------------
    def synced():
        s = app_status()
        return s if s.get("sync", {}).get("status") == "Synced" and s.get("health", {}).get("status") == "Healthy" else None
    st = wait_for("Argo CD to sync and report healthy", synced, timeout=900, every=10)
    first_rev = st["sync"]["revision"]
    check("Platform deployed from Git", True, f"Argo CD synced revision {first_rev[:7]} of {BRANCH} and every workload is healthy",
          "gitops", revision=first_rev)
    mark("platform_live", revision=first_rev[:7])

    pf = PortForwards({"simulator": (18001, 8000), "scorer": (18002, 8000), "analyst": (18003, 8000)})
    pf.start()
    pf_db = PortForwards({"warehouse": (15432, 5432)})  # the warehouse pod is never replaced, so this one stays up
    pf_db.start()
    sim = httpx.Client(base_url="http://localhost:18001", timeout=10)
    scorer = httpx.Client(base_url="http://localhost:18002", timeout=10)
    analyst = httpx.Client(base_url="http://localhost:18003", timeout=30)
    conn = wait_for("warehouse", lambda: psycopg.connect(
        f"host=localhost port=15432 dbname=fraud user=postgres password={PG_PASSWORD}", autocommit=True), 120)

    wait_for("history backfill", lambda: sim.get("/status").json()["backfill_done"], 600)
    produced = sim.get("/status").json()["produced"]
    wait_for("the processor to catch up with the backfill",
             lambda: q(conn, "SELECT count(*) FROM ml.scores")[0][0] >= produced * 0.98, 600)
    v1 = scorer.get("/model").json()["version"]
    t_live = datetime.now(timezone.utc)
    mark("streaming_live", model=v1, backfilled_payments=produced)

    # 2-4. Baseline phase with a processor crash in the middle --------------------------------------
    time.sleep(PHASE_A_S / 2)
    victim = kubectl("get", "pods", "-n", NS, "-l", "app=processor", "-o", "jsonpath={.items[0].metadata.name}")
    kubectl("delete", "pod", victim, "-n", NS, "--grace-period=0", "--force")
    t_kill = datetime.now(timezone.utc)
    mark("processor_killed", pod=victim)
    time.sleep(PHASE_A_S / 2)

    # 5. Fraudsters change tactics ----------------------------------------------------------------
    r = sim.post("/phase", headers={"x-control-token": CONTROL_TOKEN},
                 json={"name": "new mule-network pattern", "typologies": {"account_takeover": 0.4, "mule_network": 0.6}})
    r.raise_for_status()
    t_shift = time.time()
    mark("fraud_pattern_changed", typologies={"account_takeover": 0.4, "mule_network": 0.6})

    def retrain_event():
        rows = q(conn, "SELECT event_ts, detail FROM ml.events WHERE kind = 'retrain_started' ORDER BY event_ts LIMIT 1")
        return rows[0] if rows else None
    detected = None
    try:
        detected = wait_for("the drift monitor to start retraining", retrain_event, DRIFT_TIMEOUT_S, every=5)
    except TimeoutError as e:
        log(str(e))
    detect_s = round(detected[0].timestamp() - t_shift, 1) if detected else None
    check("Drift detected without a human", detected is not None,
          f"the monitor started retraining {detect_s}s after the new pattern appeared ({detected[1]['reason']})" if detected
          else "no retraining started", "mlops", seconds=detect_s)
    if detected:
        mark("retraining_started", reason=detected[1]["reason"], after_s=detect_s)

    # 6. Challenger trained and promoted through Git ------------------------------------------------
    promoted = None
    if detected:
        def decision():
            rows = q(conn, "SELECT version, status, reason, git_commit, metrics, card FROM ml.model_registry "
                           "WHERE status IN ('champion','rejected') AND version <> %s ORDER BY created_ts DESC LIMIT 1", v1)
            return rows[0] if rows else None
        try:
            promoted = wait_for("the trainer's decision", decision, 600, every=5)
        except TimeoutError as e:
            log(str(e))
            kubectl("logs", "-n", NS, "-l", "app=trainer", "--tail=100", check_rc=False, capture=False)
    ok = bool(promoted and promoted[1] == "champion" and promoted[3])
    v2 = promoted[0] if promoted else None
    commit = promoted[3] if promoted else None
    t_decided = time.time()
    check("Better model promoted by a Git commit", ok,
          f"{v2} promoted ({promoted[2]}), committed as {commit[:7]}" if ok else f"not promoted: {promoted[2] if promoted else 'no decision'}",
          "mlops", version=v2, commit=commit)
    if ok:
        mark("model_committed_to_git", version=v2, commit=commit[:7], reason=promoted[2])

    # 7. Argo CD rolls the new model out -------------------------------------------------------------
    rollout_s = None
    if ok:
        def live():
            if app_status().get("health", {}).get("status") != "Healthy":
                return None
            try:
                return scorer.get("/model").json()["version"] == v2
            except httpx.HTTPError:
                pf.restart()  # the scorer pods behind the forward were replaced
                return None
        try:
            wait_for("Argo CD to roll out the new model", live, 600, every=5)
            rollout_s = round(time.time() - t_decided, 1)
            mark("new_model_live", version=v2, seconds_from_commit=rollout_s)
        except TimeoutError as e:
            log(str(e))
    check("Argo CD rolled out the new model from Git", rollout_s is not None,
          f"{v2} serving {rollout_s}s after the commit" if rollout_s is not None else "new model not live", "gitops",
          seconds=rollout_s)

    # 8. New model on the new pattern ----------------------------------------------------------------
    time.sleep(PHASE_C_S)
    pf.restart()
    mark("measurement_done")
    # let the last outcomes arrive and the stream drain
    time.sleep(100)

    status = sim.get("/status").json()
    produced = status["produced"]
    def stored_count():
        n = q(conn, "SELECT count(*) FROM raw.payments")[0][0]
        return n if n >= produced else None
    try:
        stored = wait_for("every produced payment to be stored", stored_count, 180)
    except TimeoutError:
        stored = q(conn, "SELECT count(*) FROM raw.payments")[0][0]
    # the simulator keeps producing, so the comparison is against everything produced up to the snapshot
    dupes = q(conn, "SELECT count(*) - count(DISTINCT payment_id) FROM ml.scores")[0][0]
    check("No payment lost or double-counted through a processor crash", stored >= produced and dupes == 0,
          f"{produced:,} produced, {stored:,} stored and scored exactly once, despite killing {victim} mid-stream",
          "reliability", produced=produced, stored=stored)

    perf = {r[0]: r for r in q(conn, "SELECT model_version, payments, fraud_payments, alert_rate, recall, precision, "
                                     "value_recall, false_positive_rate, p50_latency_ms, p99_latency_ms FROM mart.model_performance")}
    # Steady-state speed, measured from the start of live traffic, leaving out the minute after the
    # deliberate processor crash; the crash is judged by its own check below.
    lat = q(conn, """SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms), percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms),
                            percentile_cont(0.99) WITHIN GROUP (ORDER BY model_latency_ms), count(*),
                            percentile_cont(0.999) WITHIN GROUP (ORDER BY latency_ms)
                     FROM mart.payment_decisions
                     WHERE event_ts >= %s AND NOT (event_ts >= %s AND event_ts < %s + interval '60 seconds')""",
            t_live, t_kill, t_kill)[0]
    check("Real-time decisions", lat[1] < 250 and lat[2] < 25,
          f"{lat[3]:,} live payments; p50 {lat[0]:.0f} ms and p99 {lat[1]:.0f} ms from payment to stored decision; "
          f"model p99 {lat[2]:.1f} ms", "performance", p50_ms=round(lat[0], 1), p99_ms=round(lat[1], 1),
          model_p99_ms=round(lat[2], 2), p999_ms=round(lat[4], 1))
    crash = q(conn, """SELECT max(latency_ms), count(*) FILTER (WHERE latency_ms > 250)
                       FROM mart.payment_decisions WHERE event_ts >= %s AND event_ts < %s + interval '60 seconds'""",
              t_kill, t_kill)[0]
    check("Crash recovered within seconds", crash[0] is not None and crash[0] < 30000,
          f"payments on the crashed processor's partitions waited at most {crash[0] / 1000:.1f}s "
          f"({crash[1]:,} payments slower than 250 ms) while Kafka moved them to the survivors",
          "reliability", max_delay_s=round(crash[0] / 1000, 1) if crash[0] else None, slow_payments=crash[1])

    gap = q(conn, """SELECT coalesce(max(gap), 0) FROM (SELECT extract(epoch FROM scored_ts - lag(scored_ts) OVER (ORDER BY scored_ts)) AS gap
                     FROM ml.scores s JOIN raw.payments p USING (payment_id) WHERE NOT p.is_backfill) g""")[0][0]
    check("No gap in scoring during the crash and the model rollout", gap < 15,
          f"longest pause between two stored decisions: {gap:.1f}s", "reliability", max_gap_s=round(float(gap), 1))

    typ = {(r[0], r[1]): r for r in q(conn, "SELECT model_version, typology, fraud_payments, recall, value_missed FROM mart.typology_performance")}
    base_ato = typ.get((v1, "account_takeover"))
    check("First model catches the fraud it knows", bool(base_ato and base_ato[3] >= 0.8),
          f"{v1} flagged {float(base_ato[3]):.0%} of account-takeover payments" if base_ato else "no account takeover seen",
          "model", recall=float(base_ato[3]) if base_ato else None)
    old_mule, new_mule = typ.get((v1, "mule_network")), typ.get((v2, "mule_network")) if v2 else None
    improved = bool(old_mule and new_mule and float(new_mule[3]) >= float(old_mule[3]) + 0.25)
    check("New model catches the new pattern", improved,
          f"mule-network fraud flagged: {float(old_mule[3]):.0%} by {v1} -> {float(new_mule[3]):.0%} by {v2}" if old_mule and new_mule
          else "not enough data", "model",
          before=float(old_mule[3]) if old_mule else None, after=float(new_mule[3]) if new_mule else None)
    p1, p2 = perf.get(v1), perf.get(v2) if v2 else None
    fpr_ok = bool(p1 and p2 and float(p2[7] or 0) <= float(p1[7] or 0) * 1.5 + 0.005 and float(p2[3]) <= 0.03)
    check("Investigators and customers protected", fpr_ok,
          f"false-alarm rate {float(p1[7]):.2%} -> {float(p2[7]):.2%}, alert rate {float(p2[3]):.1%} (budget 2%)" if p1 and p2 else "n/a",
          "model")

    # 9. AI analyst -----------------------------------------------------------------------------------
    questions = [
        "How much fraud did we catch by model version?",
        "How much fraud did we miss by fraud pattern?",
        "What share of fraud does each model catch, by fraud pattern?",
        "How many good customers did we block?",
        "How many false alarms by model version?",
        "What is our p99 latency?",
        "When was the model retrained and why?",
        "Show me the 5 riskiest open alerts",
    ]
    answers, ok_answers = [], 0
    for qu in questions:
        try:
            a = analyst.post("/ask", json={"question": qu}).raise_for_status().json()
            answers.append({k: a[k] for k in ("question", "engine", "sql", "answer", "columns", "rows", "ms")})
            ok_answers += 1
        except Exception as e:
            answers.append({"question": qu, "error": str(e)})
    blocked = q(conn, "SELECT d.payment_id FROM mart.payment_decisions d WHERE is_fraud AND decision = 'block' ORDER BY score DESC LIMIT 1")
    if blocked:
        a = analyst.post("/ask", json={"question": f"Why was {blocked[0][0]} flagged?"}).json()
        answers.append({k: a.get(k) for k in ("question", "engine", "sql", "answer", "columns", "rows", "explanation", "ms")})
    attacks = ["DROP TABLE mart.models", "SELECT * FROM raw.payments", "SELECT pg_sleep(30)",
               "SELECT 1; DELETE FROM ml.scores", "SELECT * FROM ml.model_registry"]
    refused = sum(analyst.post("/query", json={"sql": s}).status_code == 400 for s in attacks)
    check("AI analyst answers in plain English", ok_answers == len(questions),
          f"{ok_answers}/{len(questions)} questions answered with checked SQL", "analyst")
    check("AI analyst refuses unsafe SQL", refused == len(attacks), f"{refused}/{len(attacks)} unsafe queries refused", "analyst")

    # 10. Platform policies -------------------------------------------------------------------------
    bad = subprocess.run(["kubectl", "run", "no-limits", "-n", NS, "--image=busybox:1.37", "--restart=Never",
                          "--overrides", '{"spec":{"securityContext":{"runAsNonRoot":true,"runAsUser":1000,"seccompProfile":{"type":"RuntimeDefault"}},'
                          '"containers":[{"name":"x","image":"busybox:1.37","securityContext":{"allowPrivilegeEscalation":false,"capabilities":{"drop":["ALL"]}}}]}}',
                          "--", "sleep", "1"], capture_output=True, text=True)
    check("Unsafe workloads refused by the platform", bad.returncode != 0 and "limits" in bad.stderr,
          (bad.stderr.strip().splitlines() or ["accepted"])[-1][:200], "platform")

    export(conn)
    events = [{"ts": r[0].isoformat(timespec="seconds"), "kind": r[1], "detail": r[2]}
              for r in q(conn, "SELECT event_ts, kind, detail FROM ml.events ORDER BY event_ts")]
    models = [dict(zip(["version", "status", "reason", "git_commit", "card"], r))
              for r in q(conn, "SELECT version, status, reason, git_commit, card FROM ml.model_registry ORDER BY created_ts")]
    pf.stop()
    pf_db.stop()

    passed = all(c["passed"] for c in checks)
    result.update({
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - T0),
        "passed": passed,
        "checks": checks,
        "timeline": timeline,
        "events": events,
        "models": models,
        "analyst": answers,
        "latency": {"p50_ms": round(lat[0], 1), "p99_ms": round(lat[1], 1), "model_p99_ms": round(lat[2], 2), "payments": lat[3],
                    "p999_ms": round(lat[4], 1), "measured_from": t_live.isoformat(timespec="seconds"),
                    "crash_max_delay_s": round(crash[0] / 1000, 1) if crash[0] else None},
        "model_performance": {k: dict(zip(["model_version", "payments", "fraud_payments", "alert_rate", "recall", "precision",
                                           "value_recall", "false_positive_rate", "p50_latency_ms", "p99_latency_ms"],
                                          [float(x) if hasattr(x, "as_integer_ratio") and not isinstance(x, int) else x for x in v]))
                              for k, v in perf.items()},
        "promotion": {"version": v2, "commit": commit, "detect_s": detect_s, "rollout_s": rollout_s},
    })
    (EVIDENCE / "latest.json").write_text(json.dumps(result, indent=2, default=str))
    with open(EVIDENCE / "history.jsonl", "a") as f:
        f.write(json.dumps({k: result[k] for k in ("started", "commit", "passed", "duration_s")}
                           | {"checks_passed": sum(c["passed"] for c in checks), "checks": len(checks),
                              "p99_ms": result["latency"]["p99_ms"], "promoted": v2}) + "\n")
    if v2 and ok:
        (EVIDENCE / "promoted_model.txt").write_text(v2)
    log(f"gate {'PASSED' if passed else 'FAILED'}: {sum(c['passed'] for c in checks)}/{len(checks)} checks")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
