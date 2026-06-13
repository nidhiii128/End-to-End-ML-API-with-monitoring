"""
SQLite-backed prediction logger and metrics store.
Every prediction is persisted so the monitoring dashboard can query it.
"""

import sqlite3
import time
import os
from datetime import datetime, timezone
from contextlib import contextmanager
from typing import Optional

DB_PATH = os.environ.get("DB_PATH", "/data/predictions.db")


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_cursor():
    conn = get_connection()
    try:
        cur = conn.cursor()
        yield cur
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create tables if they don't exist. Called at app startup."""
    with db_cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                text        TEXT    NOT NULL,
                label       TEXT    NOT NULL,
                score       REAL    NOT NULL,
                latency_ms  REAL    NOT NULL,
                model_version TEXT  NOT NULL,
                created_at  REAL    NOT NULL   -- Unix timestamp (UTC)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_created_at ON predictions(created_at)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_label ON predictions(label)
        """)


def log_prediction(
    text: str,
    label: str,
    score: float,
    latency_ms: float,
    model_version: str,
) -> int:
    """Insert one prediction row and return its ID."""
    ts = time.time()
    with db_cursor() as cur:
        cur.execute(
            """INSERT INTO predictions (text, label, score, latency_ms, model_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (text, label, score, latency_ms, model_version, ts),
        )
        return cur.lastrowid


def get_total_count() -> int:
    with db_cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM predictions")
        return cur.fetchone()[0]


def get_metrics_summary() -> dict:
    """Aggregate metrics for the health/metrics endpoint."""
    now = time.time()
    hour_ago = now - 3600
    day_ago = now - 86400

    with db_cursor() as cur:
        cur.execute("""
            SELECT
                COUNT(*)                                          AS total,
                AVG(CASE WHEN label='POSITIVE' THEN 1.0 ELSE 0.0 END) AS pos_ratio,
                AVG(score)                                        AS avg_conf,
                AVG(latency_ms)                                   AS avg_lat,
                SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS last_hour,
                SUM(CASE WHEN created_at >= ? THEN 1 ELSE 0 END) AS last_24h
            FROM predictions
        """, (hour_ago, day_ago))
        row = cur.fetchone()

    total = row["total"] or 0
    pos_ratio = row["pos_ratio"] or 0.0

    return {
        "total_predictions": total,
        "positive_ratio": round(pos_ratio, 4),
        "negative_ratio": round(1 - pos_ratio, 4),
        "avg_confidence": round(row["avg_conf"] or 0.0, 4),
        "avg_latency_ms": round(row["avg_lat"] or 0.0, 2),
        "predictions_last_hour": row["last_hour"] or 0,
        "predictions_last_24h": row["last_24h"] or 0,
    }


def get_recent_predictions(limit: int = 200, offset: int = 0) -> list[dict]:
    """Fetch recent predictions for the dashboard."""
    with db_cursor() as cur:
        cur.execute("""
            SELECT id, text, label, score, latency_ms, model_version, created_at
            FROM predictions
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
        """, (limit, offset))
        return [dict(row) for row in cur.fetchall()]


def get_hourly_volume(hours: int = 24) -> list[dict]:
    """Return prediction count grouped by hour for the last N hours."""
    now = time.time()
    since = now - hours * 3600
    with db_cursor() as cur:
        cur.execute("""
            SELECT
                CAST((created_at - ?) / 3600 AS INTEGER) AS hour_bucket,
                COUNT(*)          AS count,
                AVG(score)        AS avg_confidence,
                AVG(latency_ms)   AS avg_latency,
                AVG(CASE WHEN label='POSITIVE' THEN 1.0 ELSE 0.0 END) AS pos_ratio
            FROM predictions
            WHERE created_at >= ?
            GROUP BY hour_bucket
            ORDER BY hour_bucket
        """, (since, since))
        return [dict(row) for row in cur.fetchall()]


def get_confidence_histogram(bins: int = 10) -> list[dict]:
    """Return score distribution bucketed into `bins` equal-width bins."""
    with db_cursor() as cur:
        cur.execute("SELECT score FROM predictions")
        scores = [row[0] for row in cur.fetchall()]

    if not scores:
        return []

    width = 1.0 / bins
    buckets: dict[int, int] = {i: 0 for i in range(bins)}
    for s in scores:
        bucket = min(int(s / width), bins - 1)
        buckets[bucket] += 1

    return [
        {
            "bin_start": round(i * width, 2),
            "bin_end": round((i + 1) * width, 2),
            "count": buckets[i],
        }
        for i in range(bins)
    ]
