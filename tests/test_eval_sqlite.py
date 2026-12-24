"""Regression tests for scripts/eval_sqlite.py."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from scripts import eval_sqlite as es


def test_sanitize_ddl_for_sqlite_strips_mysql_modifiers() -> None:
    mysql_ddl = (
        "CREATE TABLE items ("
        "id INT UNSIGNED AUTO_INCREMENT PRIMARY KEY COMMENT 'item id', "
        "updated_at TIMESTAMP ON UPDATE CURRENT_TIMESTAMP, "
        "title VARCHAR(100) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;"
    )
    sanitized = es.sanitize_ddl_for_sqlite(mysql_ddl)
    for forbidden in [
        "AUTO_INCREMENT",
        "UNSIGNED",
        "ON UPDATE CURRENT_TIMESTAMP",
        "ENGINE=InnoDB",
        "DEFAULT CHARSET=utf8mb4",
        "CHARACTER SET utf8mb4",
        "COLLATE utf8mb4_unicode_ci",
        "COMMENT 'item id'",
    ]:
        assert forbidden.lower() not in sanitized.lower()

    conn = es.setup_db(mysql_ddl)
    assert isinstance(conn, sqlite3.Connection)
    try:
        ok, rows = es.run_query_with_timeout(conn, "SELECT COUNT(*) FROM items")
        assert ok is True
        assert rows == [(0.0,)]
    finally:
        conn.close()


def test_setup_db_returns_none_cleanly_on_invalid_ddl() -> None:
    conn = es.setup_db("CREATE TABLE broken (id INT, ;;;")
    assert conn is None


def test_run_query_with_timeout_stops_runaway_recursive_cte() -> None:
    conn = es.setup_db("CREATE TABLE t (id INT);")
    assert conn is not None
    try:
        ok, err = es.run_query_with_timeout(
            conn,
            "WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r) SELECT MAX(x) FROM r",
        )
        assert ok is False
        assert isinstance(err, str)
        assert "interrupted" in err.lower()
        assert "cannot operate on a closed database" not in err.lower()
    finally:
        conn.close()


def test_is_vacuous_result_distinguishes_empty_and_single_null() -> None:
    assert es.is_vacuous_result([]) is True
    assert es.is_vacuous_result([(None,)]) is True

    assert es.is_vacuous_result([(0.0,)]) is False
    assert es.is_vacuous_result([("Alice",)]) is False
    assert es.is_vacuous_result([(None, 1.0)]) is False


def test_evaluate_file_multiset_vs_order_by_and_vacuous_accounting(tmp_path: Path) -> None:
    ddl = (
        "CREATE TABLE scores (name TEXT, pts INT); "
        "INSERT INTO scores VALUES ('Alice', 10), ('Bob', 20);"
    )
    test_rows = [
        # 0: No ORDER BY -> multiset match ignores ordering
        {"text": f"{ddl}\nQ: All names?\nA: SELECT name FROM scores ORDER BY pts ASC;"},
        # 1: No ORDER BY -> reversed order still matches
        {"text": f"{ddl}\nQ: All names unordered?\nA: SELECT name FROM scores;"},
        # 2: Vacuous empty gold result -> counts in exec_match_all, not nonvacuous
        {"text": f"{ddl}\nQ: High scorers?\nA: SELECT name FROM scores WHERE pts > 100;"},
        # 3: Vacuous [(None,)] gold result -> counts in exec_match_all, not nonvacuous
        {"text": f"{ddl}\nQ: Max over empty?\nA: SELECT MAX(pts) FROM scores WHERE pts > 100;"},
    ]
    preds = [
        # Reversed order against ORDER BY gold -> wrong_result_set
        {
            "expected": "SELECT name FROM scores ORDER BY pts ASC;",
            "generated": "SELECT name FROM scores ORDER BY pts DESC;",
            "verdict": "SQL",
        },
        # Reversed order without ORDER BY gold -> multiset PASS
        {
            "expected": "SELECT name FROM scores;",
            "generated": "SELECT name FROM scores ORDER BY pts DESC;",
            "verdict": "SQL",
        },
        # Vacuous [] match
        {
            "expected": "SELECT name FROM scores WHERE pts > 100;",
            "generated": "SELECT name FROM scores WHERE pts > 999;",
            "verdict": "SQL",
        },
        # Vacuous [(None,)] match
        {
            "expected": "SELECT MAX(pts) FROM scores WHERE pts > 100;",
            "generated": "SELECT MAX(pts) FROM scores WHERE pts > 500;",
            "verdict": "SQL",
        },
    ]
    pred_path = tmp_path / "preds.jsonl"
    pred_path.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")

    stats = es.evaluate_file(pred_path, test_rows)
    assert stats["gold_exec"] == 4
    assert stats["gold_nonvacuous"] == 2
    assert stats["pred_runs"] == 4
    assert stats["exec_match_all"] == 3
    assert stats["exec_match_nonvacuous"] == 1
    assert stats["pred_errors"] == {"wrong_result_set": 1}
