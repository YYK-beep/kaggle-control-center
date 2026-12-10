"""Lightweight SQLite state store for accounts, GPU quotas, and kernel runs."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def get_home_dir() -> Path:
    env_home = os.environ.get("KCTL_HOME")
    if env_home:
        return Path(env_home).expanduser().resolve()
    return Path.home() / ".kctl"


def mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS accounts (
    name TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    api_key TEXT NOT NULL,
    auth_type TEXT NOT NULL DEFAULT 'legacy',
    enabled INTEGER NOT NULL DEFAULT 1,
    gpu_limit_hours REAL NOT NULL DEFAULT 30.0,
    gpu_used_hours REAL NOT NULL DEFAULT 0.0,
    quota_reset_at TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    account_name TEXT NOT NULL,
    kernel_ref TEXT NOT NULL,
    source_path TEXT NOT NULL,
    use_gpu INTEGER NOT NULL DEFAULT 0,
    accelerator TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'submitted',
    failure_message TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL DEFAULT '',
    estimated_gpu_hours REAL NOT NULL DEFAULT 0.0,
    quota_deducted INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (account_name) REFERENCES accounts(name) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS quota_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_name TEXT NOT NULL,
    delta_hours REAL NOT NULL,
    reason TEXT NOT NULL,
    run_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


class Store:
    """Thread/process-safe SQLite store (zero external dependencies)."""

    def __init__(self, home_dir: Path | None = None) -> None:
        self.home_dir = home_dir or get_home_dir()
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.home_dir / "state.db"
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # ---- Accounts ----

    def _account_row_to_dict(
        self, row: sqlite3.Row, include_secret: bool = False
    ) -> dict[str, Any]:
        d = dict(row)
        d["enabled"] = bool(d["enabled"])
        d["tags"] = json.loads(d["tags"] or "[]")
        d["gpu_remaining_hours"] = round(
            max(0.0, float(d["gpu_limit_hours"]) - float(d["gpu_used_hours"])), 3
        )
        d["gpu_used_hours"] = round(float(d["gpu_used_hours"]), 3)
        d["gpu_limit_hours"] = round(float(d["gpu_limit_hours"]), 3)
        if not include_secret:
            d["api_key_masked"] = mask_secret(d.pop("api_key"))
        return d

    def upsert_account(
        self,
        name: str,
        username: str,
        api_key: str,
        auth_type: str = "legacy",
        gpu_limit_hours: float = 30.0,
        gpu_used_hours: float = 0.0,
        tags: list[str] | None = None,
        note: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        tags_json = json.dumps(tags or [], ensure_ascii=False)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT name FROM accounts WHERE name = ?", (name,)
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE accounts
                    SET username = ?, api_key = ?, auth_type = ?, enabled = ?,
                        gpu_limit_hours = ?, gpu_used_hours = ?, tags = ?,
                        note = ?, updated_at = ?
                    WHERE name = ?
                    """,
                    (
                        username,
                        api_key,
                        auth_type,
                        int(enabled),
                        gpu_limit_hours,
                        gpu_used_hours,
                        tags_json,
                        note,
                        now,
                        name,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO accounts (
                        name, username, api_key, auth_type, enabled,
                        gpu_limit_hours, gpu_used_hours, quota_reset_at,
                        tags, note, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        username,
                        api_key,
                        auth_type,
                        int(enabled),
                        gpu_limit_hours,
                        gpu_used_hours,
                        now,
                        tags_json,
                        note,
                        now,
                        now,
                    ),
                )
        return self.get_account(name, include_secret=False)  # type: ignore[return-value]

    def get_account(
        self, name: str, include_secret: bool = False
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM accounts WHERE name = ?", (name,)
            ).fetchone()
            if not row:
                return None
            return self._account_row_to_dict(row, include_secret=include_secret)

    def list_accounts(
        self, include_secret: bool = False, tag: str | None = None, only_enabled: bool = False
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            query = "SELECT * FROM accounts"
            params: list[Any] = []
            if only_enabled:
                query += " WHERE enabled = 1"
            query += " ORDER BY name ASC"
            rows = conn.execute(query, params).fetchall()

        accounts = [
            self._account_row_to_dict(r, include_secret=include_secret) for r in rows
        ]
        if tag:
            accounts = [a for a in accounts if tag in a["tags"]]

        # Attach active run counts
        active_counts = self.count_active_runs_by_account()
        for acc in accounts:
            acc["active_runs"] = active_counts.get(acc["name"], 0)
        return accounts

    def remove_account(self, name: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM accounts WHERE name = ?", (name,))
            return cur.rowcount > 0

    def set_account_enabled(self, name: str, enabled: bool) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE accounts SET enabled = ?, updated_at = ? WHERE name = ?",
                (int(enabled), now, name),
            )
            if cur.rowcount == 0:
                return None
        return self.get_account(name)

    # ---- Quota ----

    def set_quota(
        self,
        name: str,
        *,
        remaining: float | None = None,
        used: float | None = None,
        limit: float | None = None,
        reason: str = "manual calibration",
    ) -> dict[str, Any]:
        acc = self.get_account(name)
        if not acc:
            raise KeyError(f"Account not found: {name}")

        new_limit = float(limit) if limit is not None else float(acc["gpu_limit_hours"])
        if remaining is not None:
            new_used = max(0.0, new_limit - float(remaining))
        elif used is not None:
            new_used = max(0.0, float(used))
        else:
            new_used = float(acc["gpu_used_hours"])

        delta = round(new_used - float(acc["gpu_used_hours"]), 4)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE accounts
                SET gpu_limit_hours = ?, gpu_used_hours = ?, updated_at = ?
                WHERE name = ?
                """,
                (new_limit, new_used, now, name),
            )
            if delta != 0:
                conn.execute(
                    """
                    INSERT INTO quota_logs (account_name, delta_hours, reason, run_id, created_at)
                    VALUES (?, ?, ?, '', ?)
                    """,
                    (name, delta, reason, now),
                )
        return self.get_account(name)  # type: ignore[return-value]

    def deduct_quota(
        self, name: str, hours: float, reason: str = "manual deduct", run_id: str = ""
    ) -> dict[str, Any]:
        acc = self.get_account(name)
        if not acc:
            raise KeyError(f"Account not found: {name}")
        new_used = max(0.0, float(acc["gpu_used_hours"]) + float(hours))
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE accounts SET gpu_used_hours = ?, updated_at = ? WHERE name = ?",
                (new_used, now, name),
            )
            conn.execute(
                """
                INSERT INTO quota_logs (account_name, delta_hours, reason, run_id, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, float(hours), reason, run_id, now),
            )
        return self.get_account(name)  # type: ignore[return-value]

    def reset_quota(self, name: str | None = None) -> list[dict[str, Any]]:
        now = utc_now_iso()
        targets = [self.get_account(name)] if name else self.list_accounts()
        results: list[dict[str, Any]] = []
        with self._connect() as conn:
            for acc in targets:
                if not acc:
                    raise KeyError(f"Account not found: {name}")
                prev_used = float(acc["gpu_used_hours"])
                conn.execute(
                    """
                    UPDATE accounts
                    SET gpu_used_hours = 0.0, quota_reset_at = ?, updated_at = ?
                    WHERE name = ?
                    """,
                    (now, now, acc["name"]),
                )
                if prev_used > 0:
                    conn.execute(
                        """
                        INSERT INTO quota_logs (account_name, delta_hours, reason, run_id, created_at)
                        VALUES (?, ?, 'weekly quota reset', '', ?)
                        """,
                        (acc["name"], -prev_used, now),
                    )
        for acc in targets:
            if acc:
                updated = self.get_account(acc["name"])
                if updated:
                    results.append(updated)
        return results

    def list_quota_logs(
        self, account_name: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if account_name:
                rows = conn.execute(
                    "SELECT * FROM quota_logs WHERE account_name = ? ORDER BY id DESC LIMIT ?",
                    (account_name, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM quota_logs ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
        return [dict(r) for r in rows]

    # ---- Runs ----

    def _run_row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["use_gpu"] = bool(d["use_gpu"])
        d["quota_deducted"] = bool(d["quota_deducted"])
        d["estimated_gpu_hours"] = round(float(d["estimated_gpu_hours"]), 4)
        return d

    def create_run(
        self,
        account_name: str,
        kernel_ref: str,
        source_path: str,
        use_gpu: bool,
        accelerator: str = "",
        status: str = "submitted",
        note: str = "",
    ) -> dict[str, Any]:
        run_id = f"r_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    id, account_name, kernel_ref, source_path, use_gpu,
                    accelerator, status, failure_message, started_at,
                    finished_at, estimated_gpu_hours, quota_deducted, note, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, '', 0.0, 0, ?, ?)
                """,
                (
                    run_id,
                    account_name,
                    kernel_ref,
                    source_path,
                    int(use_gpu),
                    accelerator,
                    status,
                    now,
                    note,
                    now,
                ),
            )
        return self.get_run(run_id)  # type: ignore[return-value]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            return self._run_row_to_dict(row) if row else None

    def get_latest_run_by_kernel(
        self, kernel_ref: str, account_name: str | None = None
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            if account_name:
                row = conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE kernel_ref = ? AND account_name = ?
                    ORDER BY started_at DESC LIMIT 1
                    """,
                    (kernel_ref, account_name),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE kernel_ref = ?
                    ORDER BY started_at DESC LIMIT 1
                    """,
                    (kernel_ref,),
                ).fetchone()
            return self._run_row_to_dict(row) if row else None

    def update_run_status(
        self,
        run_id: str,
        status: str,
        failure_message: str = "",
        finished_at: str | None = None,
        estimated_gpu_hours: float | None = None,
        quota_deducted: bool | None = None,
    ) -> dict[str, Any]:
        run = self.get_run(run_id)
        if not run:
            raise KeyError(f"Run not found: {run_id}")
        now = utc_now_iso()
        new_finished = finished_at if finished_at is not None else run["finished_at"]
        new_est = (
            float(estimated_gpu_hours)
            if estimated_gpu_hours is not None
            else float(run["estimated_gpu_hours"])
        )
        new_deducted = (
            int(quota_deducted)
            if quota_deducted is not None
            else int(run["quota_deducted"])
        )
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = ?, failure_message = ?, finished_at = ?,
                    estimated_gpu_hours = ?, quota_deducted = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    failure_message,
                    new_finished,
                    new_est,
                    new_deducted,
                    now,
                    run_id,
                ),
            )
        return self.get_run(run_id)  # type: ignore[return-value]

    def list_runs(
        self,
        account_name: str | None = None,
        status: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if account_name:
            clauses.append("account_name = ?")
            params.append(account_name)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM runs {where} ORDER BY started_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._run_row_to_dict(r) for r in rows]

    def count_active_runs_by_account(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT account_name, COUNT(*) AS cnt
                FROM runs
                WHERE status IN ('submitted', 'queued', 'running')
                GROUP BY account_name
                """
            ).fetchall()
        return {r["account_name"]: int(r["cnt"]) for r in rows}
