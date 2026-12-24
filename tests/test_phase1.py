"""Unit tests for Phase 1 core modules (prompt, guardrail, executor, repair)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from app.executor import ExecutionResult, execute_sandboxed
from app.guardrail import GuardrailResult, validate_sql
from app.prompt import build_repair_prompt, build_sql_prompt, extract_sql
from app.repair import PipelineResult, extract_schema_tables, run_text2sql_pipeline

SAMPLE_SCHEMA = """
CREATE TABLE users (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(50) NOT NULL,
    dept VARCHAR(30)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
CREATE TABLE orders (
    id INT PRIMARY KEY,
    user_id INT UNSIGNED,
    total INT
);
INSERT INTO users (id, name, dept) VALUES (1, 'Alice', 'eng'), (2, 'Bob', 'sales');
INSERT INTO orders (id, user_id, total) VALUES (10, 1, 250), (11, 1, 100), (12, 2, 75);
""".strip()


# ---------------------------------------------------------------------------
# Prompt & extraction tests
# ---------------------------------------------------------------------------


def test_build_sql_prompt_bpe_boundary_no_trailing_space() -> None:
    prompt = build_sql_prompt("  CREATE TABLE t (id INT);  \n", "  How many rows? \n")
    assert prompt == "CREATE TABLE t (id INT);\nQ: How many rows?\nA:"
    assert prompt.endswith("\nA:")
    assert not prompt.endswith("\nA: ")


def test_build_repair_prompt_bpe_boundary_and_context() -> None:
    prompt = build_repair_prompt(
        schema_ddl="  CREATE TABLE users (id INT, name TEXT); ",
        question="  List user names  ",
        failed_sql="  SELECT full_name FROM users;  ",
        sqlite_error="  OperationalError: no such column: full_name  ",
    )
    assert prompt.endswith("\nA:")
    assert not prompt.endswith("\nA: ")
    assert "CREATE TABLE users (id INT, name TEXT);" in prompt
    assert "List user names" in prompt
    assert "SELECT full_name FROM users;" in prompt
    assert "OperationalError: no such column: full_name" in prompt


def test_extract_sql_strips_fences_and_preserves_statements() -> None:
    fenced = "```sql\nSELECT id, name\nFROM users\nWHERE id = 1;\n```\nHere is your query."
    assert extract_sql(fenced) == "SELECT id, name FROM users WHERE id = 1;"

    plain_with_prose = "SELECT name FROM users;\n\nThis selects every user name."
    assert extract_sql(plain_with_prose) == "SELECT name FROM users;"

    stacked = "SELECT 1; DROP TABLE users;"
    assert extract_sql(stacked) == "SELECT 1; DROP TABLE users;"

    prefixed = "Here is the SQL query:\nSELECT name FROM users;"
    assert extract_sql(prefixed) == "SELECT name FROM users;"

    assert extract_sql("   \n\t  ") == ""


# ---------------------------------------------------------------------------
# AST guardrail tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE users",
        "DELETE FROM users WHERE id = 1",
        "UPDATE users SET name = 'mallory'",
        "INSERT INTO users (id, name) VALUES (99, 'mallory')",
        "ALTER TABLE users ADD COLUMN role TEXT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA table_info(users)",
        "ATTACH DATABASE ':memory:' AS aux",
        "DETACH DATABASE aux",
        "BEGIN TRANSACTION",
        "COMMIT",
        "ROLLBACK",
        "SELECT * INTO backup_users FROM users",
        "EXPLAIN SELECT * FROM users",
        "VACUUM",
    ],
)
def test_guardrail_blocks_forbidden_statements(bad_sql: str) -> None:
    res = validate_sql(bad_sql, allowed_tables=["users", "orders"])
    assert isinstance(res, GuardrailResult)
    assert res.allowed is False
    assert res.sanitized_sql is None
    assert res.reason


def test_guardrail_blocks_stacked_multi_statement() -> None:
    res = validate_sql("SELECT 1; DROP TABLE users;", allowed_tables=["users"])
    assert res.allowed is False
    assert res.sanitized_sql is None
    assert res.reason

    res2 = validate_sql("SELECT * FROM users; SELECT * FROM orders;", allowed_tables=["users", "orders"])
    assert res2.allowed is False
    assert res2.sanitized_sql is None


def test_guardrail_blocks_comment_hidden_and_cte_mutations() -> None:
    res1 = validate_sql("/* hi */ DELETE FROM users", allowed_tables=["users"])
    assert res1.allowed is False
    assert res1.sanitized_sql is None

    res2 = validate_sql("-- harmless\nDROP TABLE users", allowed_tables=["users"])
    assert res2.allowed is False
    assert res2.sanitized_sql is None

    res3 = validate_sql(
        "WITH d AS (DELETE FROM users RETURNING *) SELECT * FROM d",
        allowed_tables=["users"],
    )
    assert res3.allowed is False
    assert res3.sanitized_sql is None


def test_guardrail_blocks_empty_and_parse_errors() -> None:
    for bad in ["", "   ", "-- only comment", "SELECT * FORM users"]:
        res = validate_sql(bad)
        assert res.allowed is False
        assert res.sanitized_sql is None
        assert res.reason


@pytest.mark.parametrize(
    "sys_sql",
    [
        "SELECT * FROM sqlite_master",
        "SELECT name FROM sqlite_temp_master",
        "SELECT * FROM sqlite_schema",
        "SELECT * FROM sqlite_temp_schema",
        "SELECT * FROM main.sqlite_master",
        'SELECT * FROM "sqlite_master"',
        "SELECT * FROM temp.sqlite_temp_master",
    ],
)
def test_guardrail_blocks_sqlite_system_tables(sys_sql: str) -> None:
    res = validate_sql(sys_sql)
    assert res.allowed is False
    assert res.sanitized_sql is None
    assert res.reason


@pytest.mark.parametrize(
    "fn_sql",
    [
        "SELECT load_extension('evil.so')",
        "SELECT LOAD_EXTENSION('/tmp/evil.so', 'sqlite3_evil_init')",
        "SELECT * FROM pragma_table_info('users')",
    ],
)
def test_guardrail_blocks_dangerous_functions(fn_sql: str) -> None:
    res = validate_sql(fn_sql, allowed_tables=["users"])
    assert res.allowed is False
    assert res.sanitized_sql is None
    assert res.reason


def test_guardrail_enforces_allowed_tables_case_insensitively() -> None:
    blocked = validate_sql("SELECT * FROM secrets", allowed_tables=["users", "orders"])
    assert blocked.allowed is False
    assert blocked.sanitized_sql is None
    assert "secrets" in (blocked.reason or "").lower()

    subquery_escape = validate_sql(
        "SELECT * FROM users WHERE EXISTS (SELECT 1 FROM secrets WHERE secrets.id = users.id)",
        allowed_tables=["users", "orders"],
    )
    assert subquery_escape.allowed is False
    assert subquery_escape.sanitized_sql is None

    sys_subquery = validate_sql(
        "SELECT * FROM users WHERE id IN (SELECT rootpage FROM sqlite_master)",
        allowed_tables=["users"],
    )
    assert sys_subquery.allowed is False

    allowed = validate_sql("SELECT name FROM USERS", allowed_tables=["users"])
    assert allowed.allowed is True
    assert allowed.sanitized_sql is not None
    assert [t.lower() for t in allowed.tables] == ["users"]


def test_guardrail_allows_select_join_and_injects_default_limit() -> None:
    sql = "SELECT u.name, o.total FROM users u JOIN orders o ON u.id = o.user_id"
    res = validate_sql(sql, allowed_tables=["users", "orders"], max_rows=100)
    assert res.allowed is True
    assert res.reason is None
    assert res.limit_applied is True
    assert res.sanitized_sql is not None
    assert res.sanitized_sql.endswith("LIMIT 100")
    assert {t.lower() for t in res.tables} == {"users", "orders"}


def test_guardrail_resolves_cte_aliases_vs_physical_tables() -> None:
    cte_sql = (
        "WITH user_totals AS ("
        "  SELECT user_id, SUM(total) AS spend FROM orders GROUP BY user_id"
        ") "
        "SELECT u.name, ut.spend FROM users u JOIN user_totals ut ON u.id = ut.user_id"
    )
    res = validate_sql(cte_sql, allowed_tables=["users", "orders"])
    assert res.allowed is True
    assert res.reason is None
    assert res.limit_applied is True
    assert res.sanitized_sql is not None
    assert "LIMIT 100" in res.sanitized_sql
    assert {t.lower() for t in res.tables} == {"users", "orders"}

    recursive_sql = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 5) "
        "SELECT x FROM cnt"
    )
    rec_res = validate_sql(recursive_sql, allowed_tables=["users"])
    assert rec_res.allowed is True
    assert rec_res.tables == []


def test_guardrail_allows_union_and_injects_limit() -> None:
    sql = "SELECT id FROM users UNION SELECT user_id FROM orders"
    res = validate_sql(sql, allowed_tables=["users", "orders"])
    assert res.allowed is True
    assert res.limit_applied is True
    assert res.sanitized_sql is not None
    assert res.sanitized_sql.endswith("LIMIT 100")
    assert {t.lower() for t in res.tables} == {"users", "orders"}


def test_guardrail_clamps_large_limit_and_keeps_smaller_limit() -> None:
    clamped = validate_sql("SELECT * FROM users LIMIT 9999", allowed_tables=["users"], max_rows=100)
    assert clamped.allowed is True
    assert clamped.limit_applied is True
    assert clamped.sanitized_sql is not None
    assert "LIMIT 100" in clamped.sanitized_sql
    assert "9999" not in clamped.sanitized_sql

    neg_limit = validate_sql("SELECT * FROM users LIMIT -1", allowed_tables=["users"], max_rows=100)
    assert neg_limit.allowed is True
    assert neg_limit.limit_applied is True
    assert neg_limit.sanitized_sql is not None
    assert "LIMIT 100" in neg_limit.sanitized_sql

    kept = validate_sql("SELECT * FROM users LIMIT 25", allowed_tables=["users"], max_rows=100)
    assert kept.allowed is True
    assert kept.limit_applied is False
    assert kept.sanitized_sql is not None
    assert "LIMIT 25" in kept.sanitized_sql

    subq_limit = validate_sql(
        "SELECT * FROM users LIMIT (SELECT 1000) OFFSET 5",
        allowed_tables=["users"],
        max_rows=100,
    )
    assert subq_limit.allowed is True
    assert subq_limit.limit_applied is True
    assert subq_limit.sanitized_sql == "SELECT * FROM users LIMIT 100 OFFSET 5"


# ---------------------------------------------------------------------------
# Sandboxed SQLite executor tests
# ---------------------------------------------------------------------------


def test_executor_returns_columns_rows_and_handles_mysql_ddl() -> None:
    res = execute_sandboxed(
        SAMPLE_SCHEMA,
        "SELECT name, dept FROM users ORDER BY id LIMIT 100",
    )
    assert isinstance(res, ExecutionResult)
    assert res.ok is True
    assert res.columns == ["name", "dept"]
    assert res.rows == [["Alice", "eng"], ["Bob", "sales"]]
    assert res.row_count == 2
    assert res.execution_ms >= 0.0
    assert res.error is None


@pytest.mark.parametrize(
    "write_sql",
    [
        "INSERT INTO users (id, name, dept) VALUES (99, 'Mallory', 'sec')",
        "DELETE FROM users WHERE id = 1",
        "UPDATE users SET name = 'Mallory'",
        "DROP TABLE users",
    ],
)
def test_executor_pragma_query_only_blocks_writes_if_guardrail_bypassed(write_sql: str) -> None:
    res = execute_sandboxed(SAMPLE_SCHEMA, write_sql)
    assert res.ok is False
    assert res.rows == []
    assert res.row_count == 0
    assert res.error is not None
    assert "readonly" in res.error.lower()


def test_executor_timeout_on_runaway_recursive_cte() -> None:
    runaway = (
        "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) "
        "SELECT MAX(x) FROM r"
    )
    res = execute_sandboxed(SAMPLE_SCHEMA, runaway, timeout_s=0.1)
    assert res.ok is False
    assert res.error is not None
    assert "cannot operate on a closed database" not in res.error.lower()
    assert "timeout" in res.error.lower() or "interrupted" in res.error.lower()
    assert res.execution_ms < 2000.0


def test_executor_reports_sql_and_ddl_errors() -> None:
    bad_query = execute_sandboxed(SAMPLE_SCHEMA, "SELECT missing_col FROM users")
    assert bad_query.ok is False
    assert bad_query.error is not None
    assert "no such column" in bad_query.error.lower()

    bad_ddl = execute_sandboxed("CREATE TABLE (broken syntax", "SELECT 1")
    assert bad_ddl.ok is False
    assert bad_ddl.error is not None


# ---------------------------------------------------------------------------
# Bounded self-repair pipeline tests
# ---------------------------------------------------------------------------


def test_extract_schema_tables_ignores_indexes_and_extracts_tables() -> None:
    ddl = """
    CREATE TABLE users (id INT PRIMARY KEY);
    CREATE INDEX idx_users_id ON users(id);
    CREATE TABLE IF NOT EXISTS "orders" (id INT, user_id INT);
    CREATE VIEW active_users AS SELECT id FROM users;
    """
    assert extract_schema_tables(ddl) == ["users", "orders", "active_users"]


def test_pipeline_happy_path_succeeds_in_one_attempt() -> None:
    seen_prompts: list[str] = []

    def fake_gen(prompt: str) -> tuple[str, float]:
        seen_prompts.append(prompt)
        return "SELECT name FROM users WHERE dept = 'eng'", 12.5

    res = run_text2sql_pipeline(
        schema_ddl=SAMPLE_SCHEMA,
        question="Which users work in eng?",
        generate_fn=fake_gen,
    )
    assert isinstance(res, PipelineResult)
    assert len(seen_prompts) == 1
    assert seen_prompts[0].endswith("\nA:")
    assert res.executed is True
    assert res.repaired is False
    assert res.attempts == 1
    assert res.columns == ["name"]
    assert res.rows == [["Alice"]]
    assert res.row_count == 1
    assert res.raw_sql == "SELECT name FROM users WHERE dept = 'eng'"
    assert res.sql is not None and "LIMIT 100" in res.sql
    assert res.generation_ms == pytest.approx(12.5)
    assert res.blocked_reason is None
    assert res.error is None
    assert len(res.trace) == 1


def test_pipeline_repairs_sqlite_error_on_single_retry() -> None:
    seen_prompts: list[str] = []
    responses = [
        ("SELECT full_name FROM users ORDER BY id", 10.0),
        ("SELECT name FROM users ORDER BY id", 14.0),
    ]

    def fake_gen(prompt: str) -> tuple[str, float]:
        idx = len(seen_prompts)
        seen_prompts.append(prompt)
        return responses[idx]

    res = run_text2sql_pipeline(
        schema_ddl=SAMPLE_SCHEMA,
        question="List all user names",
        generate_fn=fake_gen,
        max_retries=1,
    )
    assert len(seen_prompts) == 2
    assert seen_prompts[1].endswith("\nA:")
    assert "no such column: full_name" in seen_prompts[1]
    assert "SELECT full_name FROM users ORDER BY id" in seen_prompts[1]
    assert res.executed is True
    assert res.repaired is True
    assert res.attempts == 2
    assert res.columns == ["name"]
    assert res.rows == [["Alice"], ["Bob"]]
    assert res.row_count == 2
    assert res.generation_ms == pytest.approx(24.0)
    assert res.blocked_reason is None
    assert res.error is None
    assert len(res.trace) == 2


def test_pipeline_guardrail_block_aborts_without_retry() -> None:
    calls = 0

    def fake_gen(prompt: str) -> tuple[str, float]:
        nonlocal calls
        calls += 1
        return "DROP TABLE users;", 8.0

    res = run_text2sql_pipeline(
        schema_ddl=SAMPLE_SCHEMA,
        question="Delete all users",
        generate_fn=fake_gen,
        max_retries=2,
    )
    assert calls == 1
    assert res.attempts == 1
    assert res.executed is False
    assert res.repaired is False
    assert res.sql is None
    assert res.blocked_reason is not None
    assert len(res.trace) == 1


def test_pipeline_persistent_sqlite_error_stops_at_max_retries() -> None:
    calls = 0

    def fake_gen(prompt: str) -> tuple[str, float]:
        nonlocal calls
        calls += 1
        return "SELECT missing_column FROM users", 5.0

    res = run_text2sql_pipeline(
        schema_ddl=SAMPLE_SCHEMA,
        question="Get missing column",
        generate_fn=fake_gen,
        max_retries=1,
    )
    assert calls == 2
    assert res.attempts == 2
    assert res.executed is False
    assert res.repaired is False
    assert res.blocked_reason is None
    assert res.error is not None
    assert "no such column" in res.error.lower()
    assert len(res.trace) == 2


def test_pipeline_blocks_malicious_repair_attempt() -> None:
    responses = [
        ("SELECT bad_col FROM users", 5.0),
        ("DROP TABLE users;", 5.0),
    ]
    calls = 0

    def fake_gen(prompt: str) -> tuple[str, float]:
        nonlocal calls
        out = responses[calls]
        calls += 1
        return out

    res = run_text2sql_pipeline(
        schema_ddl=SAMPLE_SCHEMA,
        question="List user names",
        generate_fn=fake_gen,
        max_retries=1,
    )
    assert calls == 2
    assert res.executed is False
    assert res.sql is None
    assert res.blocked_reason is not None
    assert res.attempts == 2


def _iter_top_level_nodes(stmts: list[ast.stmt]):
    for stmt in stmts:
        yield stmt
        if isinstance(stmt, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    yield from _iter_top_level_nodes([child])
                elif isinstance(child, ast.ExceptHandler):
                    yield from _iter_top_level_nodes(child.body)


def test_app_modules_do_not_import_mlx_at_top_level() -> None:
    app_dir = Path(__file__).resolve().parent.parent / "app"
    core_files = {"__init__.py", "prompt.py", "guardrail.py", "executor.py", "repair.py"}
    py_files = sorted(app_dir.glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        nodes = ast.walk(tree) if path.name in core_files else _iter_top_level_nodes(tree.body)
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("mlx", "mlx_lm")), path.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("mlx", "mlx_lm")), path.name
