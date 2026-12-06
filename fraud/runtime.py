"""Shared plumbing for the services: settings, warehouse connections and the event stream."""
from __future__ import annotations

import json
import logging
import os
import time

import psycopg

log = logging.getLogger("fraud")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")

KAFKA = os.getenv("KAFKA_BOOTSTRAP", "kafka.fraud.svc.cluster.local:9092")
TOPIC_PAYMENTS = "payments"
TOPIC_OUTCOMES = "outcomes"


def env(name: str, default: str | None = None) -> str:
    v = os.getenv(name, default)
    if v is None:
        raise RuntimeError(f"missing setting {name}")
    return v


def db_url(role: str = "pipeline") -> str:
    host = env("PGHOST", "warehouse.fraud.svc.cluster.local")
    pw = env("ANALYST_PASSWORD" if role == "analyst" else "PIPELINE_PASSWORD", "")
    db = env("PGDATABASE", "fraud")
    return f"host={host} port=5432 dbname={db} user={role} password={pw} connect_timeout=5"


def connect(role: str = "pipeline", retries: int = 60) -> psycopg.Connection:
    for i in range(retries):
        try:
            return psycopg.connect(db_url(role), autocommit=True)
        except psycopg.OperationalError as e:
            if i == retries - 1:
                raise
            log.info("warehouse not ready (%s), retrying", str(e).strip()[:80])
            time.sleep(2)
    raise RuntimeError("unreachable")


def producer():
    from confluent_kafka import Producer
    return Producer({"bootstrap.servers": KAFKA, "linger.ms": 5, "acks": "all",
                     "enable.idempotence": True, "compression.type": "lz4"})


def consumer(group: str, topics: list[str]):
    from confluent_kafka import Consumer
    c = Consumer({"bootstrap.servers": KAFKA, "group.id": group, "auto.offset.reset": "earliest",
                  "enable.auto.commit": False, "max.poll.interval.ms": 300000,
                  # a crashed replica's partitions move to the survivors within seconds
                  "session.timeout.ms": 6000, "heartbeat.interval.ms": 2000,
                  # incremental rebalancing: surviving replicas keep their partitions while one is replaced
                  "partition.assignment.strategy": "cooperative-sticky"})
    c.subscribe(topics)
    return c


def dumps(d: dict) -> bytes:
    return json.dumps(d, separators=(",", ":")).encode()


def record_event(conn: psycopg.Connection, kind: str, **detail) -> None:
    conn.execute("INSERT INTO ml.events (kind, detail) VALUES (%s, %s)", (kind, json.dumps(detail)))
