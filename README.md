# Real-Time Fraud Detection That Learns and Redeploys Itself

**A fraud platform for a mobile-money business. Payments stream through Kafka and each one gets a decision in milliseconds. When fraudsters change tactics, the platform notices, retrains, commits the better model to Git and rolls it out with Argo CD, with no human in the loop. Investigators can ask the warehouse questions in plain English.**

The business problem: fraud teams lose money twice. A model that was good last month quietly stops catching a new scam, and nobody notices until the chargebacks arrive. And if the model is too jumpy, it blocks good customers and buries investigators in false alarms. This project closes that gap end to end: data engineering, machine learning, analytics and DevOps working as one system.

🔗 **Live evidence dashboard:** https://khoro2001.github.io/realtime-fraud-detection-platform/

![Evidence dashboard](docs/images/dashboard_overview.png)

---

## What one run proves

On every change and weekly, GitHub Actions builds the whole platform on a fresh Kubernetes cluster and hands it to Argo CD. It then streams payments through it and plays out a real fraud story:

| # | Check | Result in the run of 6 December 2026 |
|---|---|---|
| 1 | **Platform deployed from Git** | Argo CD synced the branch; every workload healthy |
| 2 | **Real-time decisions** | 49,750 live payments; **p50 21 ms, p99 68 ms** from payment to stored decision; the model itself p99 **3.7 ms** |
| 3 | **No payment lost through a crash** | A stream processor was killed mid-stream: 89,322 payments produced, every one stored and scored exactly once |
| 4 | **Crash recovered within seconds** | Kafka moved the dead replica's partitions to the survivors; the longest wait was **1.8 s** |
| 5 | **No gap in scoring** | Longest pause between two decisions across the crash and the model rollout: 0.2 s |
| 6 | **First model catches the fraud it knows** | `v1-baseline` flagged **98%** of account-takeover payments |
| 7 | **Drift detected without a human** | Fraudsters switched tactics; **192 s** later the monitor started retraining (recall 0.52 against 0.99 at validation, on 107 confirmed frauds, 3 checks in a row) |
| 8 | **Better model promoted by a Git commit** | On the same held-out payments: PR-AUC **0.694 → 0.894**, recall 0.71 → 0.95. The trainer committed it as [`00000b7`](https://github.com/Khoro2001/realtime-fraud-detection-platform/commit/00000b725d34b74cbe45c6a0a8e9c2d78cb26d5b) |
| 9 | **Argo CD rolled it out** | The new model was serving **28.5 s** after the commit |
| 10 | **New model catches the new pattern** | Mule-network fraud flagged: **20% → 67%**; account takeover 98% → 100% |
| 11 | **Investigators and customers protected** | False-alarm rate 0.78% → 1.37%, alert rate 2.7% |
| 12 | **AI analyst answers in plain English** | 8 of 8 business questions answered with checked SQL |
| 13 | **AI analyst refuses unsafe SQL** | 5 of 5 refused (`DROP`, raw tables, `pg_sleep`, stacked statements, the model registry) |
| 14 | **Unsafe workloads refused** | A pod without resource limits was rejected by the self-healing platform's admission policy |

Across the whole run, **90% of the value of confirmed fraud** was stopped for review or blocked. Every run's evidence is on the [dashboard](https://khoro2001.github.io/realtime-fraud-detection-platform/), and the raw results are in [`evidence/latest.json`](evidence/latest.json).

**The trade-off, stated plainly.** Catching the new pattern cost some precision on genuine customers. The retrained model's alert rate was 2.7% against a 2% investigator budget, and its false-alarm rate rose from 0.78% to 1.37%. Alert precision still improved, from 41% to 51% of alerts being real fraud. The promotion rules allow this within limits: no more than 1.5× the champion's false-alarm rate plus half a point, and an alert rate within 25% of the budget on held-out data.

### What the run caught while this platform was being built
1. **A type bug that only shows up live.** PostgreSQL returns epoch timestamps as `numeric`, and the trainer crashed on it. Drift had been detected correctly, but no model was ever promoted. A warehouse test now runs the whole trainer against a real database.
2. **Retraining too early.** The first version retrained on the first sign of drift, when only about a minute of the new fraud had been confirmed, and the new model caught just 34% of it. Retraining now waits until the drop persists across three checks, and recent payments carry three times the weight. The new model catches about two-thirds.
3. **Queues and slow failover.** At first, live payments queued behind the replayed history. Then, after the processor crash, Kafka's default 45-second session timeout and stop-the-world rebalancing left some payments waiting over 10 seconds. Live traffic now starts only once the history is processed, and a 6-second timeout with cooperative rebalancing brought the worst case down to under 2 seconds.
4. **Liveness probes killing busy workers.** Under load the Python workers answered their health checks slowly, so Kubernetes kept restarting them. That caused rebalances and latency spikes. Probe timeouts now fit real behaviour.

---

## The fraud story the run plays out

1. **History is replayed.** The simulator replays 10 minutes of payments at full speed, so every account has recent activity before live traffic starts.
2. **Normal trading.** Payments stream at 60 per second. Fraud follows PaySim's own pattern, the *account takeover*: a fraudster empties a victim's wallet into a fresh mule account, which cashes it out. The first model (`v1-baseline`) was trained on exactly this and catches it.
3. **Chaos.** Halfway through, a stream processor is killed mid-stream. Kafka hands its partitions to the surviving replicas; offsets are only committed after a batch is safely in the warehouse, and every write is idempotent, so no payment is lost or counted twice.
4. **Fraudsters change tactics.** The simulator switches most fraud to a *mule network*: several smaller transfers, a slice of the balance each, to recruited mules who are long-standing customers with normal history, who then cash out. No single payment looks extreme, so the first model lets most of it through.
5. **The platform notices on its own.** Confirmed outcomes arrive late, as chargebacks do. The drift monitor compares the live model's recall on recent confirmed payments with its validation recall. When it has dropped by more than 25 points on enough confirmed fraud, the monitor starts a training Job.
6. **A challenger is trained and judged fairly.** The trainer uses every confirmed payment *with the exact features it was scored on* (point-in-time correct, no leakage). It holds out whole fraud incidents from the most recent data, and scores the challenger and the live champion on the same held-out payments. It promotes only if the challenger is clearly better (PR-AUC up at least 0.05, recall not lower) without breaking the investigators' alert budget or flagging more genuine customers.
7. **Promotion is a Git commit.** The trainer commits the new model and its model card to the deployment branch through the GitHub API, in one atomic commit.
8. **Argo CD rolls it out.** The model is part of the Kustomize configuration, so a new model means a new ConfigMap. Argo CD syncs the commit and the scoring pods roll one at a time behind a PodDisruptionBudget, with no gap in decisions.
9. **The new model is measured** on the new pattern, the AI analyst is questioned, and the platform's admission policies are tested.

---

## Architecture

```
                 ┌──────────────────────── kind cluster (Terraform: self-healing platform module + Argo CD) ────────────────────────┐
                 │                                                                                                                 │
  PaySim-        │   ┌───────────┐   payments    ┌────────────────────┐  features  ┌──────────────┐                                │
  calibrated ────┼──►│ simulator │──────────────►│  stream processor  │───────────►│    scorer    │  LightGBM, ~1 ms               │
  payments       │   └─────┬─────┘    Kafka      │  ×3, Redis state   │◄───────────│  ×2 (HPA)    │◄── model ConfigMap ◄─┐         │
                 │         │ outcomes (late)     └─────────┬──────────┘  decision  └──────────────┘                      │         │
                 │         ▼                               │ payments, features, decisions                                │         │
                 │   ┌───────────┐                         ▼                                                              │         │
                 │   │  labeler  │──────────────►┌────────────────────┐   read-only   ┌───────────────┐                   │         │
                 │   └───────────┘  confirmed    │ PostgreSQL         │◄──────────────│  AI analyst   │◄── plain English  │         │
                 │                  outcomes     │ raw · ml · mart    │   mart views  └───────────────┘                   │         │
                 │                               └──┬──────────────┬──┘                                                   │         │
                 │                                  │ recall check │ training data                                        │         │
                 │                          ┌───────▼──────┐  ┌────▼────────┐   commit model + card   ┌─────────┐  sync  │         │
                 │                          │ drift monitor│─►│ trainer Job │────────────────────────►│   Git   │──────► Argo CD    │
                 │                          └──────────────┘  └─────────────┘                         └─────────┘                  │
                 │   Prometheus + alert rules · admission policies from the self-healing platform · Pod Security "restricted"      │
                 └─────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Data
- **Source:** [PaySim](https://github.com/EdgarLopezPhD/PaySim), the public mobile-money fraud simulator. Its authors published aggregated statistics extracted from a month of real mobile-money logs from an African country: transaction-type mix by hour, amount distributions, client activity profiles and opening balances. The simulator here draws every payment from those statistics. The files are downloaded from a pinned commit and checked against SHA-256 hashes.
- **Fraud volume** is deliberately far higher than in real life (about 2% of payments instead of PaySim's 0.13%), so a short run contains enough fraud to learn from.
- Amounts are in PaySim's currency units.

### Features (computed live, identical in training)
Eighteen features from the payment itself, the bank's account records (account age, balance) and recent activity kept in Redis sorted sets: how many payments the sender made in the last 2 and 10 minutes and to how many recipients, whether the recipient is new for this sender, how much money flowed into the recipient from how many senders, how much of what an account just received is now leaving it, the share of the balance being moved, and more. The same `features.compute()` runs in the stream processor (Redis) and in training (in-memory), so there is no training/serving skew; a test proves both stores give identical features.

### Decisions
- **block**: scores where at least 90% of blocked payments were fraud on held-out data;
- **review**: the next riskiest payments, up to the investigators' capacity (2% of payments);
- **approve**: everything else.

### Warehouse (PostgreSQL)
- `raw.payments` and `raw.outcomes`: what the processor saw, and the truth once known.
- `ml.scores`: every decision, with the features behind it, the model version and latency.
- `ml.model_registry`, `ml.drift_checks` and `ml.events`: every model with its card, metrics and Git commit, every drift check, and the platform's timeline.
- `mart.*` views: fraud caught versus missed per minute, model and pattern performance, the alert queue and latency. These are the only objects the AI analyst and Power BI read.
- Roles: `pipeline` writes; `analyst` is read-only, limited to the marts, with a 5-second statement timeout.

### AI analyst
Ask *"How much fraud did we miss by fraud pattern?"* or *"Why was P0000123456 flagged?"* and get an answer, the SQL behind it, and the rows.
- **Built-in semantic planner (default):** maps the question onto governed metrics (fraud value caught, missed or blocked; recall; precision; false alarms; good customers blocked; latency) and dimensions (model, pattern, payment type, minute), with filters for payment type, model and time window. It is deterministic, and no data leaves the cluster.
- **Claude (optional):** writes the SQL itself when an `ANTHROPIC_API_KEY` secret is configured.
- **One guard for both:** SQL is parsed with `sqlglot`. It must be a single SELECT, may only read the `mart` views, may not call server functions such as `pg_sleep` or `pg_read_file`, and gets a row limit. It then runs under the read-only role. A `/query` endpoint gives SQL users the same guard rails.
- **"Why was this flagged?"** returns the model's SHAP contributions for that payment, so an investigator sees which behaviour drove the score.

---

## Business view

The marts are modelled in a Power BI project ([`powerbi/`](powerbi/), PBIP format: TMDL semantic model and PBIR report, generated by `build_pbip.py`), reading the exported marts from [`data/`](data/):

- **Overview:** payments scored, fraud caught, value caught, alert rate, alert precision and p99 decision time; fraud value caught versus missed per minute; recall by pattern and model; missed value by payment type. A model-version slicer.
- **Models:** the registry (before and after PR-AUC and recall, the Git commit and the reason) and decision latency per minute.
- **Investigations:** the riskiest alerts, with status (open, confirmed fraud or false alarm), false alarms and missed fraud value.

---

## Tech stack

| Area | Tools |
|---|---|
| Streaming | Apache Kafka 4.4 (KRaft, no ZooKeeper), confluent-kafka |
| Online features | Redis (sorted-set time windows, shared by all processor replicas) |
| Machine learning | LightGBM, scikit-learn, pandas, NumPy; SHAP explanations; population stability index |
| Services | Python 3.12, FastAPI, Uvicorn, httpx |
| Warehouse | PostgreSQL 16 (schemas, BRIN indexes, mart views, roles and grants) |
| AI analyst | Semantic planner plus optional Claude; sqlglot SQL guard |
| GitOps | Argo CD (Helm), Kustomize overlays, model as a ConfigMap, commits through the GitHub Git Data API |
| Platform | Kubernetes (kind) built by Terraform through the [self-healing platform](https://github.com/Khoro2001/self-healing-store-platform) module; Prometheus, PodMonitor, PrometheusRule; HPA and PDB; ValidatingAdmissionPolicy; Pod Security "restricted" |
| CI/CD and supply chain | GitHub Actions, Trivy (image and config scans), Syft SBOM (SPDX), cosign keyless signing, GHCR |
| Analytics | Power BI (PBIP: TMDL and PBIR), Chart.js and PapaParse dashboard on GitHub Pages |
| Testing | pytest (simulator, features, model, analyst guard, warehouse end to end on a real PostgreSQL), fakeredis, kubeconform, terraform validate |

---

## Folder structure

```
realtime-fraud-detection-platform/
├── fraud/                       # the core library
│   ├── paysim.py                # pinned, hash-checked PaySim calibration
│   ├── simulator.py             # payment simulator with account-takeover and mule-network fraud
│   ├── features.py              # real-time features (Redis or in-memory store)
│   ├── model.py                 # LightGBM training, time-aware split, thresholds, SHAP, PSI
│   ├── analyst.py               # semantic planner, optional Claude, SQL guard
│   └── runtime.py               # settings, warehouse and Kafka connections
├── services/                    # one container image, one entrypoint per service
│   ├── simulator.py             # streams payments; history replay; fraud-pattern control
│   ├── processor.py             # Kafka → features → scorer → warehouse (idempotent, at-least-once)
│   ├── scorer.py                # model-serving API (/score, /explain, /model)
│   ├── labeler.py               # releases outcomes late, like chargebacks
│   ├── monitor.py               # drift monitor; starts training Jobs
│   ├── trainer.py               # challenger vs champion; promotes through a Git commit
│   └── analyst_api.py           # plain-English questions (/ask) and guarded SQL (/query)
├── sql/                         # warehouse schema, mart views, roles
├── deploy/
│   ├── base/                    # Kafka, Redis, PostgreSQL, services, trainer, RBAC, HPA/PDB, monitoring, policies
│   ├── overlays/gate/           # what each run deploys; its model/ starts at the baseline
│   ├── overlays/production/     # the production configuration; model/ is the latest promoted model
│   └── argocd/application.yaml  # the Argo CD application
├── infra/terraform/             # self-healing platform module + Argo CD
├── gate/run_gate.py             # the end-to-end run and its checks
├── scripts/train_baseline.py    # trains v1 (deterministic)
├── tests/                       # unit, API and warehouse tests
├── powerbi/                     # Power BI project (PBIP) and its generator
├── docs/                        # evidence dashboard (GitHub Pages)
├── evidence/                    # results of the latest run and the run history
├── data/                        # warehouse marts exported by the latest run
├── Dockerfile
└── .github/workflows/platform.yml
```

---

## Design decisions

- **The model lives in Git.** Promotion is a commit and rollback is a revert. Argo CD is the only thing that changes the cluster, and the model card (training data, thresholds, validation metrics, the champion's score on the same data, and the reason for promotion) sits next to the model.
- **Training data is what the model actually saw.** Features are stored with each decision, so retraining never uses information that did not exist when the payment was authorised.
- **Fair comparisons.** The challenger and the champion are judged on the same held-out payments, holding out whole incidents, so a model is never tested on an attack it has already seen.
- **Thresholds follow the fraud team, not the model:** an alert budget for review, and a precision target for blocking.
- **Exactly-once results from at-least-once delivery:** offsets are committed after the warehouse write, and every insert is idempotent.
- **Least privilege throughout:** read-only analyst role, a guard on every query, an RBAC role that only lets the monitor start training Jobs, non-root read-only containers, and secrets created at deploy time, never stored in Git.
- **Honest limits:**
  - the fraud rate is inflated so a 30-minute run has enough fraud to learn from;
  - "days" of chargeback delay are compressed into 30–90 seconds;
  - the cluster is a single-machine kind cluster, so Kafka and PostgreSQL run as single replicas.
