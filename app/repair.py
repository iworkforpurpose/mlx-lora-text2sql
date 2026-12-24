"""Bounded generate -> guardrail -> sandboxed-execute -> repair orchestration."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.executor import execute_sandboxed, sanitize_ddl_for_sqlite
from app.guardrail import validate_sql
from app.prompt import build_repair_prompt, build_sql_prompt, extract_sql

GeneratorFn = Callable[[str], tuple[str, float]]

_CREATE_TABLE_FALLBACK_RE = re.compile(
    r"CREATE\s+(?:TEMP(?:ORARY)?\s+)?(?:TABLE|VIEW)\s+"
    r"(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?:[`\"\[]?(\w+)[`\"\]]?\.)?[`\"\[]?(\w+)[`\"\]]?",
    flags=re.IGNORECASE,
)


@dataclass
class AttemptRecord:
    """Structured telemetry for a single generation/validation/execution attempt."""

    attempt: int
    prompt: str
    raw_output: str
    raw_sql: str
    sanitized_sql: str | None
    guardrail_allowed: bool
    blocked_reason: str | None
    executed: bool
    row_count: int
    generation_ms: float
    execution_ms: float
    error: str | None


@dataclass
class PipelineResult:
    """End-to-end result returned by ``run_text2sql_pipeline``."""

    sql: str | None
    raw_sql: str
    executed: bool
    repaired: bool
    attempts: int
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    generation_ms: float
    execution_ms: float
    total_ms: float
    blocked_reason: str | None
    error: str | None
    trace: list[AttemptRecord] = field(default_factory=list)


def _extract_tables_from_ast(stmts: list[exp.Expression | None]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for stmt in stmts:
        if not isinstance(stmt, exp.Create):
            continue
        kind = str(stmt.args.get("kind", "")).upper()
        if kind not in {"TABLE", "VIEW"}:
            continue
        target = stmt.this.this if isinstance(stmt.this, exp.Schema) else stmt.this
        if not isinstance(target, exp.Table) or not target.name:
            continue
        db_name = target.db
        canonical = (
            f"{db_name}.{target.name}"
            if db_name and db_name.lower() != "main"
            else target.name
        )
        key = canonical.lower()
        if key not in seen:
            seen.add(key)
            names.append(canonical)
    return names


def extract_schema_tables(schema_ddl: str) -> list[str]:
    """Extract declared physical table/view names from ``schema_ddl`` via sqlglot."""
    cleaned = sanitize_ddl_for_sqlite(schema_ddl).strip()
    if not cleaned:
        return []

    try:
        stmts = sqlglot.parse(cleaned, read="sqlite")
        return _extract_tables_from_ast(stmts)
    except SqlglotError:
        pass

    # Fallback: parse individual DDL statements so one quirky INSERT doesn't hide tables.
    names: list[str] = []
    seen: set[str] = set()
    for chunk in cleaned.split(";"):
        stmt_text = chunk.strip()
        if not stmt_text:
            continue
        try:
            parsed = sqlglot.parse(stmt_text, read="sqlite")
            extracted = _extract_tables_from_ast(parsed)
        except SqlglotError:
            extracted = []
            for db_part, tbl_part in _CREATE_TABLE_FALLBACK_RE.findall(stmt_text):
                extracted.append(
                    f"{db_part}.{tbl_part}"
                    if db_part and db_part.lower() != "main"
                    else tbl_part
                )
        for name in extracted:
            key = name.lower()
            if key not in seen:
                seen.add(key)
                names.append(name)
    return names


def run_text2sql_pipeline(
    schema_ddl: str,
    question: str,
    generate_fn: GeneratorFn,
    max_retries: int = 1,
    max_rows: int = 100,
    timeout_s: float = 0.5,
    enforce_schema_tables: bool = True,
) -> PipelineResult:
    """Run prompt generation, AST guardrail validation, sandboxed SQLite execution, and bounded repair."""
    if max_retries < 0:
        raise ValueError(f"max_retries must be non-negative, got {max_retries}")

    t0 = time.perf_counter()
    allowed_tables = extract_schema_tables(schema_ddl) if enforce_schema_tables else None

    trace: list[AttemptRecord] = []
    total_gen_ms = 0.0
    total_exec_ms = 0.0

    last_raw_sql = ""
    last_sanitized_sql: str | None = None
    last_error: str | None = None

    for attempt in range(max_retries + 1):
        if attempt == 0:
            prompt = build_sql_prompt(schema_ddl, question)
        else:
            prompt = build_repair_prompt(
                schema_ddl=schema_ddl,
                question=question,
                failed_sql=last_sanitized_sql or last_raw_sql,
                sqlite_error=last_error or "",
            )

        raw_output, gen_ms = generate_fn(prompt)
        total_gen_ms += float(gen_ms)
        raw_sql = extract_sql(raw_output)
        last_raw_sql = raw_sql

        guard = validate_sql(raw_sql, allowed_tables=allowed_tables, max_rows=max_rows)
        if not guard.allowed or guard.sanitized_sql is None:
            trace.append(
                AttemptRecord(
                    attempt=attempt,
                    prompt=prompt,
                    raw_output=raw_output,
                    raw_sql=raw_sql,
                    sanitized_sql=None,
                    guardrail_allowed=False,
                    blocked_reason=guard.reason,
                    executed=False,
                    row_count=0,
                    generation_ms=round(float(gen_ms), 3),
                    execution_ms=0.0,
                    error=None,
                )
            )
            return PipelineResult(
                sql=None,
                raw_sql=raw_sql,
                executed=False,
                repaired=False,
                attempts=attempt + 1,
                columns=[],
                rows=[],
                row_count=0,
                generation_ms=round(total_gen_ms, 3),
                execution_ms=round(total_exec_ms, 3),
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                blocked_reason=guard.reason,
                error=None,
                trace=trace,
            )

        exec_res = execute_sandboxed(schema_ddl, guard.sanitized_sql, timeout_s=timeout_s)
        total_exec_ms += exec_res.execution_ms
        last_sanitized_sql = guard.sanitized_sql

        trace.append(
            AttemptRecord(
                attempt=attempt,
                prompt=prompt,
                raw_output=raw_output,
                raw_sql=raw_sql,
                sanitized_sql=guard.sanitized_sql,
                guardrail_allowed=True,
                blocked_reason=None,
                executed=exec_res.ok,
                row_count=exec_res.row_count,
                generation_ms=round(float(gen_ms), 3),
                execution_ms=exec_res.execution_ms,
                error=exec_res.error,
            )
        )

        if exec_res.ok:
            return PipelineResult(
                sql=guard.sanitized_sql,
                raw_sql=raw_sql,
                executed=True,
                repaired=attempt > 0,
                attempts=attempt + 1,
                columns=exec_res.columns,
                rows=exec_res.rows,
                row_count=exec_res.row_count,
                generation_ms=round(total_gen_ms, 3),
                execution_ms=round(total_exec_ms, 3),
                total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                blocked_reason=None,
                error=None,
                trace=trace,
            )

        last_error = exec_res.error

    return PipelineResult(
        sql=last_sanitized_sql,
        raw_sql=last_raw_sql,
        executed=False,
        repaired=False,
        attempts=max_retries + 1,
        columns=[],
        rows=[],
        row_count=0,
        generation_ms=round(total_gen_ms, 3),
        execution_ms=round(total_exec_ms, 3),
        total_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        blocked_reason=None,
        error=last_error,
        trace=trace,
    )
