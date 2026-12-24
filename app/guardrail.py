"""Deterministic AST-based SQL safety guardrail powered by sqlglot."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import build_scope

_FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Into,
    exp.Copy,
    exp.Analyze,
    exp.Set,
    exp.Use,
    exp.Grant,
    exp.Revoke,
    exp.TruncateTable,
    exp.Merge,
)

_BLOCKED_SYSTEM_TABLES: frozenset[str] = frozenset(
    {
        "sqlite_master",
        "sqlite_temp_master",
        "sqlite_schema",
        "sqlite_temp_schema",
    }
)

_BLOCKED_FUNCTIONS: frozenset[str] = frozenset(
    {
        "load_extension",
        "fts3_tokenizer",
        "readfile",
        "writefile",
        "edit",
    }
)


@dataclass
class GuardrailResult:
    """Outcome of AST guardrail validation and row-cap enforcement."""

    allowed: bool
    sanitized_sql: str | None
    reason: str | None
    tables: list[str]
    limit_applied: bool


def _reject(reason: str) -> GuardrailResult:
    return GuardrailResult(
        allowed=False,
        sanitized_sql=None,
        reason=reason,
        tables=[],
        limit_applied=False,
    )


def _is_readonly_root(node: exp.Expression | None) -> bool:
    if isinstance(node, exp.Select):
        return True
    if isinstance(node, exp.SetOperation):
        return _is_readonly_root(node.left) and _is_readonly_root(node.right)
    if isinstance(node, exp.Subquery):
        return _is_readonly_root(node.this)
    return False


def _resolve_physical_tables(ast: exp.Expression) -> list[exp.Table]:
    """Return physical Table nodes, excluding CTE aliases via sqlglot scope."""
    try:
        root_scope = build_scope(ast)
    except Exception:
        root_scope = None

    if root_scope is not None:
        tables: list[exp.Table] = []
        for scope in root_scope.traverse():
            for source in scope.sources.values():
                if isinstance(source, exp.Table):
                    tables.append(source)
        return tables

    cte_names = {
        cte.alias_or_name.lower()
        for cte in ast.find_all(exp.CTE)
        if cte.alias_or_name
    }
    return [
        tbl
        for tbl in ast.find_all(exp.Table)
        if tbl.db or tbl.name.lower() not in cte_names
    ]


def _apply_row_limit(ast: exp.Expression, max_rows: int) -> tuple[exp.Expression, bool]:
    """Unconditionally enforce an explicit integer ``LIMIT <= max_rows`` at top level.

    Missing limits, non-integer/subquery limits, negative limits (SQLite ``LIMIT -1``
    parsed as ``Var(ALL)``), and integer limits exceeding ``max_rows`` are replaced
    with ``LIMIT max_rows`` (``limit_applied=True``). Existing integer limits in
    ``[0, max_rows]`` are preserved unmodified (``limit_applied=False``).
    """
    limit_node = ast.args.get("limit")
    if limit_node is None:
        return ast.limit(max_rows), True

    expr = limit_node.expression
    current_limit: int | None = None
    if isinstance(expr, exp.Literal) and not expr.is_string:
        try:
            current_limit = int(expr.this)
        except (TypeError, ValueError):
            current_limit = None

    if current_limit is None or current_limit < 0 or current_limit > max_rows:
        return ast.limit(max_rows), True

    return ast, False


def validate_sql(
    sql: str,
    allowed_tables: Iterable[str] | None = None,
    max_rows: int = 100,
) -> GuardrailResult:
    """Validate and sanitize candidate SQL using SQLite-dialect AST inspection."""
    if max_rows <= 0:
        raise ValueError(f"max_rows must be positive, got {max_rows}")

    candidate = sql.strip()
    if not candidate:
        return _reject("Empty SQL query")

    try:
        parsed = sqlglot.parse(candidate, read="sqlite")
    except SqlglotError as exc:
        return _reject(f"SQL parse error: {exc}")

    if len(parsed) != 1 or parsed[0] is None:
        if len(parsed) > 1:
            return _reject("Multiple SQL statements are not allowed")
        return _reject("Empty SQL statement")

    ast = parsed[0]

    for node in ast.walk():
        if isinstance(node, _FORBIDDEN_EXPRESSIONS):
            return _reject(f"Disallowed SQL expression: {type(node).__name__}")
        if isinstance(node, exp.Func):
            func_name = (
                node.name if isinstance(node, exp.Anonymous) else node.sql_name()
            ).strip().lower()
            if func_name in _BLOCKED_FUNCTIONS or func_name.startswith("pragma_"):
                return _reject(f"Disallowed SQL function: {func_name}")

    if not _is_readonly_root(ast):
        return _reject(
            f"Only read-only SELECT/WITH/set-operation queries are allowed (got {type(ast).__name__})"
        )

    allowed_set: set[str] | None = None
    if allowed_tables is not None:
        allowed_set = {t.strip().lower() for t in allowed_tables if t and t.strip()}

    physical_tables: list[str] = []
    seen_tables: set[str] = set()

    for tbl in _resolve_physical_tables(ast):
        table_name = tbl.name
        if not table_name:
            continue

        table_lower = table_name.lower()
        if table_lower in _BLOCKED_SYSTEM_TABLES or table_lower.startswith(
            ("sqlite_", "pragma_")
        ):
            return _reject(f"Access to SQLite system table is not allowed: {table_name}")

        db_name = tbl.db
        db_lower = db_name.lower() if db_name else ""
        qualified_lower = f"{db_lower}.{table_lower}" if db_lower else table_lower

        if allowed_set is not None:
            if db_lower and db_lower != "main":
                is_allowed = qualified_lower in allowed_set
            else:
                is_allowed = table_lower in allowed_set or (
                    bool(db_lower) and qualified_lower in allowed_set
                )
            if not is_allowed:
                display = f"{db_name}.{table_name}" if db_name else table_name
                return _reject(f"Unknown or disallowed physical table: {display}")

        canonical = (
            f"{db_name}.{table_name}" if db_name and db_lower != "main" else table_name
        )
        dedupe_key = canonical.lower()
        if dedupe_key not in seen_tables:
            seen_tables.add(dedupe_key)
            physical_tables.append(canonical)

    bounded_ast, limit_applied = _apply_row_limit(ast, max_rows=max_rows)
    sanitized_sql = bounded_ast.sql(dialect="sqlite")

    return GuardrailResult(
        allowed=True,
        sanitized_sql=sanitized_sql,
        reason=None,
        tables=sorted(physical_tables, key=str.lower),
        limit_applied=limit_applied,
    )
