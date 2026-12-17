"""Lightweight SQLite persistence for GitPilot task & tool-call history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StateStore:
    """Stores agent runs and tool calls in a local SQLite database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    tool_calls_json TEXT NOT NULL,
                    reply TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT NOT NULL DEFAULT '',
                    model_used TEXT NOT NULL DEFAULT '',
                    hops_json TEXT NOT NULL DEFAULT '[]',
                    duration_ms INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(runs)").fetchall()}
            for col, ddl in [
                ("model_used", "TEXT NOT NULL DEFAULT ''"),
                ("hops_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("duration_ms", "INTEGER NOT NULL DEFAULT 0"),
            ]:
                if col not in cols:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {col} {ddl}")
            conn.commit()

    def record_run(
        self,
        session_id: str,
        user_prompt: str,
        tool_calls: list[dict[str, Any]],
        reply: str,
        status: str = "ok",
        error: str = "",
        model_used: str = "",
        hops: list[dict[str, Any]] | None = None,
        duration_ms: int = 0,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (
                    created_at, session_id, user_prompt, tool_calls_json,
                    reply, status, error, model_used, hops_json, duration_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    session_id,
                    user_prompt,
                    json.dumps(tool_calls),
                    reply,
                    status,
                    error,
                    model_used,
                    json.dumps(hops or []),
                    int(duration_ms),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "session_id": row["session_id"],
                    "user_prompt": row["user_prompt"],
                    "tool_calls": json.loads(row["tool_calls_json"]),
                    "reply": row["reply"],
                    "status": row["status"],
                    "error": row["error"],
                    "model_used": row["model_used"],
                    "hops": json.loads(row["hops_json"] or "[]"),
                    "duration_ms": row["duration_ms"],
                }
            )
        return results
