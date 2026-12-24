"""Sandboxed in-memory SQLite execution engine with read-only lock and timeouts."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

_PROGRESS_CHECK_INTERVAL = 10_000


@dataclass
class ExecutionResult:
    """Result of executing a SQL query against a fresh ephemeral SQLite DB."""

    ok: bool
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    execution_ms: float
    error: str | None


def sanitize_ddl_for_sqlite(ctx: str) -> str:
    """Strip common MySQL-only DDL modifiers that SQLite rejects."""
    s = ctx
    s = re.sub(r"\bAUTO_INCREMENT\b", "", s, flags=re.I)
    s = re.sub(r"\bUNSIGNED\b", "", s, flags=re.I)
    s = re.sub(r"\bON\s+UPDATE\s+CURRENT_TIMESTAMP\b", "", s, flags=re.I)
    s = re.sub(r"\bENGINE\s*=\s*\w+", "", s, flags=re.I)
    s = re.sub(r"\bDEFAULT\s+CHARSET\s*=\s*\w+", "", s, flags=re.I)
    s = re.sub(r"\bCHARACTER\s+SET\s+\w+", "", s, flags=re.I)
    s = re.sub(r"\bCOLLATE\s+\w+", "", s, flags=re.I)
    s = re.sub(r"\bCOMMENT\s+'[^']*'", "", s, flags=re.I)
    return s


def execute_sandboxed(
    schema_ddl: str,
    sql: str,
    timeout_s: float = 0.5,
) -> ExecutionResult:
    """Execute SQL inside a fresh ``:memory:`` SQLite database under strict sandbox controls.

    Creates an ephemeral in-memory database, applies ``schema_ddl`` under a progress-handler
    timeout, locks the connection with ``PRAGMA query_only = ON`` prior to running ``sql``,
    and clears the progress handler before closing the connection in ``finally``.
    """
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")

    query = sql.strip()
    if not query:
        return ExecutionResult(
            ok=False,
            columns=[],
            rows=[],
            row_count=0,
            execution_ms=0.0,
            error="Empty SQL query",
        )

    start = time.perf_counter()
    conn = sqlite3.connect(":memory:")
    try:
        ddl_deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(
            lambda: 1 if time.monotonic() > ddl_deadline else 0,
            _PROGRESS_CHECK_INTERVAL,
        )
        try:
            sanitized_ddl = sanitize_ddl_for_sqlite(schema_ddl)
            if sanitized_ddl.strip():
                conn.executescript(sanitized_ddl)
        except sqlite3.Error as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ExecutionResult(
                ok=False,
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=round(elapsed_ms, 3),
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            conn.set_progress_handler(None, 0)

        conn.execute("PRAGMA query_only = ON")

        query_deadline = time.monotonic() + timeout_s
        conn.set_progress_handler(
            lambda: 1 if time.monotonic() > query_deadline else 0,
            _PROGRESS_CHECK_INTERVAL,
        )
        try:
            cur = conn.execute(query)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            raw_rows = cur.fetchall() if cur.description else []
            rows = [list(row) for row in raw_rows]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ExecutionResult(
                ok=True,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                execution_ms=round(elapsed_ms, 3),
                error=None,
            )
        except sqlite3.Error as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, sqlite3.OperationalError) and "interrupted" in str(exc).lower():
                err_msg = f"Query timeout after {timeout_s}s ({err_msg})"
            return ExecutionResult(
                ok=False,
                columns=[],
                rows=[],
                row_count=0,
                execution_ms=round(elapsed_ms, 3),
                error=err_msg,
            )
        finally:
            conn.set_progress_handler(None, 0)
    finally:
        conn.close()
