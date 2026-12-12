"""Persist harness events. Separate from Constellar snapshots and KG events."""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

from app.harness.schema import HarnessEvent, make_event, PolicyMeta

DB_DIR = "db"
DB_PATH = os.path.join(DB_DIR, "harness_events.db")

_log: EventLog | None = None


class EventLog:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._ensure()

    def _conn(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        return c

    def _ensure(self) -> None:
        conn = self._conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS harness_events (
                    event_id TEXT PRIMARY KEY,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    policy TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_harness_session_ts ON harness_events(session_id, ts)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_harness_step ON harness_events(step_id)"
            )
            conn.commit()
        finally:
            conn.close()

    def append(self, event: HarnessEvent) -> None:
        conn = self._conn()
        try:
            conn.execute(
                """
                INSERT INTO harness_events
                    (event_id, ts, session_id, step_id, event_type, schema_version, payload, policy)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.ts,
                    event.session_id,
                    event.step_id,
                    event.event_type,
                    event.schema_version,
                    json.dumps(event.payload),
                    json.dumps(event.policy),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def emit(
        self,
        event_type: str,
        *,
        session_id: str,
        step_id: str,
        payload: dict[str, Any],
        policy: PolicyMeta | dict[str, Any] | None = None,
    ) -> HarnessEvent:
        event = make_event(
            event_type,
            session_id=session_id,
            step_id=step_id,
            payload=payload,
            policy=policy,
        )
        self.append(event)
        return event

    def _rows_to_events(self, rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "event_id": r["event_id"],
                    "ts": r["ts"],
                    "session_id": r["session_id"],
                    "step_id": r["step_id"],
                    "event_type": r["event_type"],
                    "schema_version": r["schema_version"],
                    "payload": json.loads(r["payload"]),
                    "policy": json.loads(r["policy"]),
                }
            )
        return out

    def list_for_session(self, session_id: str, limit: int = 500) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            rows = conn.execute(
                """
                SELECT event_id, ts, session_id, step_id, event_type, schema_version, payload, policy
                FROM harness_events
                WHERE session_id = ?
                ORDER BY ts ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return self._rows_to_events(rows)
        finally:
            conn.close()

    def list_window(
        self,
        *,
        ts_min: float | None = None,
        ts_max: float | None = None,
        session_id: str | None = None,
        limit: int = 100_000,
    ) -> list[dict[str, Any]]:
        """Replay window for overnight train. Ordered by ts ASC. Fail loud on bad bounds."""
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if ts_min is not None and ts_max is not None and ts_min > ts_max:
            raise ValueError(f"ts_min ({ts_min}) > ts_max ({ts_max})")
        clauses: list[str] = []
        params: list[Any] = []
        if ts_min is not None:
            clauses.append("ts >= ?")
            params.append(ts_min)
        if ts_max is not None:
            clauses.append("ts <= ?")
            params.append(ts_max)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT event_id, ts, session_id, step_id, event_type, schema_version, payload, policy
            FROM harness_events
            {where}
            ORDER BY ts ASC
            LIMIT ?
        """
        params.append(limit)
        conn = self._conn()
        try:
            rows = conn.execute(sql, params).fetchall()
            return self._rows_to_events(rows)
        finally:
            conn.close()


def get_event_log() -> EventLog:
    global _log
    if _log is None:
        _log = EventLog()
    return _log
