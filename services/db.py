"""PostgreSQL repository using plain psycopg2 SQL (simple, readable, no ORM)."""

from __future__ import annotations

import os
from typing import Any

import psycopg2
from psycopg2.extras import Json, RealDictCursor


def get_database_url() -> str:
    return os.getenv(
        "DATABASE_URL",
        "postgresql://finguard:finguard@localhost:5432/finguard",
    )


class PostgresRepository:
    """Thin data-access layer for scored transactions and analyst feedback."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or get_database_url()

    def _connect(self):
        return psycopg2.connect(self.database_url)

    def ping(self) -> bool:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone()[0] == 1
        except Exception:
            return False

    def save_scored_transaction(self, record: dict[str, Any]) -> None:
        """Persist a scored transaction. Idempotent on transaction_id for safe Kafka retries."""
        sql = """
            INSERT INTO scored_transactions (
                transaction_id, transaction_dt, card_proxy, transaction_amt,
                product_cd, fraud_prob, is_alert, threshold_used, latency_ms,
                top_reasons_json, raw_features_json
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (transaction_id) DO NOTHING
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    int(record["transaction_id"]),
                    float(record["transaction_dt"]),
                    record["card_proxy"],
                    float(record["transaction_amt"]),
                    record.get("product_cd"),
                    float(record["fraud_prob"]),
                    bool(record["is_alert"]),
                    float(record["threshold_used"]),
                    float(record["latency_ms"]),
                    Json(record.get("top_reasons")) if record.get("top_reasons") is not None else None,
                    Json(record.get("raw_features")) if record.get("raw_features") is not None else None,
                ),
            )

    def get_alerts(
        self,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Return flagged transactions joined with their latest analyst feedback."""
        base_sql = """
            WITH latest_fb AS (
                SELECT DISTINCT ON (transaction_id)
                    transaction_id, decision, analyst_note, created_at AS feedback_at
                FROM analyst_feedback
                ORDER BY transaction_id, created_at DESC
            )
            SELECT
                s.transaction_id,
                s.transaction_dt,
                s.card_proxy,
                s.transaction_amt,
                s.product_cd,
                s.fraud_prob,
                s.is_alert,
                s.threshold_used,
                s.latency_ms,
                s.top_reasons_json AS top_reasons,
                s.scored_at,
                COALESCE(f.decision, 'pending') AS status,
                f.analyst_note,
                f.feedback_at
            FROM scored_transactions s
            LEFT JOIN latest_fb f ON s.transaction_id = f.transaction_id
            WHERE s.is_alert = TRUE
        """
        params: list[Any] = []
        if status and status != "all":
            base_sql += " AND COALESCE(f.decision, 'pending') = %s"
            params.append(status)

        base_sql += " ORDER BY s.fraud_prob DESC, s.scored_at DESC LIMIT %s OFFSET %s"
        params.extend([limit, offset])

        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(base_sql, params)
            rows = [dict(r) for r in cur.fetchall()]
        return rows

    def save_feedback(
        self,
        transaction_id: int,
        decision: str,
        analyst_note: str | None = None,
    ) -> dict[str, Any]:
        """Record an analyst decision for an existing scored transaction."""
        sql = """
            INSERT INTO analyst_feedback (transaction_id, decision, analyst_note)
            VALUES (%s, %s, %s)
            RETURNING id, transaction_id, decision, analyst_note, created_at
        """
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (int(transaction_id), decision, analyst_note))
            row = cur.fetchone()
        return dict(row)

    def get_history(
        self,
        card_proxy: str,
        before_dt: float | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Look up earlier scored transactions for a card_proxy (also reused by Phase 3)."""
        sql = """
            SELECT
                transaction_id, transaction_dt, card_proxy, transaction_amt,
                product_cd, fraud_prob, is_alert, latency_ms, scored_at
            FROM scored_transactions
            WHERE card_proxy = %s
        """
        params: list[Any] = [card_proxy]
        if before_dt is not None:
            sql += " AND transaction_dt < %s"
            params.append(float(before_dt))

        sql += " ORDER BY transaction_dt DESC LIMIT %s"
        params.append(limit)

        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]

    def get_stats(self) -> dict[str, Any]:
        """Aggregate live counts, alert rate, latency percentiles, and feedback breakdown."""
        summary_sql = """
            SELECT
                COUNT(*)::int AS total_scored,
                COALESCE(SUM(CASE WHEN is_alert THEN 1 ELSE 0 END), 0)::int AS total_alerts,
                COALESCE(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms), 0) AS p50_latency_ms,
                COALESCE(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms), 0) AS p95_latency_ms,
                COALESCE(PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms), 0) AS p99_latency_ms,
                COALESCE(AVG(latency_ms), 0) AS avg_latency_ms
            FROM scored_transactions
        """
        fb_sql = """
            WITH latest_fb AS (
                SELECT DISTINCT ON (s.transaction_id)
                    s.transaction_id,
                    COALESCE(f.decision, 'pending') AS status
                FROM scored_transactions s
                LEFT JOIN analyst_feedback f ON s.transaction_id = f.transaction_id
                WHERE s.is_alert = TRUE
                ORDER BY s.transaction_id, f.created_at DESC
            )
            SELECT status, COUNT(*)::int AS cnt
            FROM latest_fb
            GROUP BY status
        """
        with self._connect() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(summary_sql)
            stats = dict(cur.fetchone())
            cur.execute(fb_sql)
            fb_counts = {r["status"]: r["cnt"] for r in cur.fetchall()}

        total = stats["total_scored"]
        alerts = stats["total_alerts"]
        return {
            "total_scored": total,
            "total_alerts": alerts,
            "alert_rate_pct": round((alerts / total) * 100, 2) if total else 0.0,
            "p50_latency_ms": round(float(stats["p50_latency_ms"]), 2),
            "p95_latency_ms": round(float(stats["p95_latency_ms"]), 2),
            "p99_latency_ms": round(float(stats["p99_latency_ms"]), 2),
            "avg_latency_ms": round(float(stats["avg_latency_ms"]), 2),
            "alert_status_counts": {
                "pending": fb_counts.get("pending", 0),
                "confirmed_fraud": fb_counts.get("confirmed_fraud", 0),
                "false_positive": fb_counts.get("false_positive", 0),
                "needs_review": fb_counts.get("needs_review", 0),
            },
        }
