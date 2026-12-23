"""Execution-accuracy evaluator using in-memory SQLite.

Scores saved outputs_*.jsonl files produced by scripts/evaluate.py without
rerunning model inference.

Metrics reported on the SQLite-executable SELECT/WITH subset:
  - SQLite Exec Rate: predicted SQL runs without sqlite3.Error
  - Exec Acc (all gold-exec): result matches expected SQL (incl. [] / [(None,)])
  - Exec Acc (non-vacuous): result matches where gold returned real rows/values
  - Order handling: order-sensitive only if gold SQL contains ORDER BY;
    otherwise compares multisets (collections.Counter of normalized rows).

Usage:
  uv run python scripts/eval_sqlite.py results/outputs_baseline.jsonl results/outputs_v0.jsonl
"""

import argparse
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

TEST_DATA = Path(__file__).parent.parent / "data" / "test.jsonl"
TIMEOUT_SECONDS = 0.5
MAX_ROWS = 5000


def normalize_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip().lower()
    return re.sub(r"\s+", " ", sql)


def split_text_example(text: str) -> tuple[str, str]:
    parts = text.rsplit("\nA: ", 1)
    prompt = parts[0]
    sql = parts[1].strip() if len(parts) > 1 else ""
    return prompt, sql


def extract_sql_context(prompt: str) -> str:
    if "\nQ: " in prompt:
        return prompt.split("\nQ: ", 1)[0].strip()
    return prompt.strip()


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


def is_select_query(sql: str) -> bool:
    return bool(re.match(r"^\s*(SELECT|WITH)\b", sql, flags=re.I))


def normalize_val(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return float(int(v))
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace").strip()
    return str(v).strip()


def normalize_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(normalize_val(v) for v in r) for r in rows]


def run_query_with_timeout(conn: sqlite3.Connection, sql: str) -> tuple[bool, list[tuple] | str]:
    deadline = time.monotonic() + TIMEOUT_SECONDS

    def handler():
        return 1 if time.monotonic() > deadline else 0

    conn.set_progress_handler(handler, 10000)
    try:
        cur = conn.execute(sql.strip())
        rows = cur.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            return False, f"row_limit_exceeded(>{MAX_ROWS})"
        return True, normalize_rows(rows)
    except (sqlite3.Error, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        conn.set_progress_handler(None, 0)


def setup_db(ctx: str) -> sqlite3.Connection | None:
    conn = sqlite3.connect(":memory:")
    deadline = time.monotonic() + TIMEOUT_SECONDS
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
    failed = False
    try:
        conn.executescript(sanitize_ddl_for_sqlite(ctx))
    except sqlite3.Error:
        failed = True
    finally:
        conn.set_progress_handler(None, 0)
    if failed:
        conn.close()
        return None
    return conn


def is_vacuous_result(rows: list[tuple]) -> bool:
    return len(rows) == 0 or rows == [(None,)]


def evaluate_file(pred_path: Path, test_rows: list[dict]) -> dict:
    preds = [json.loads(line) for line in open(pred_path)]
    if len(preds) > len(test_rows):
        raise ValueError(f"{pred_path} has {len(preds)} rows, test file only has {len(test_rows)}")

    skips = Counter()
    stats = {
        "total": len(preds),
        "gold_exec": 0,
        "gold_nonvacuous": 0,
        "legacy_exact_on_exec": 0,
        "pred_runs": 0,
        "exec_match_all": 0,
        "exec_match_nonvacuous": 0,
        "wrong_insert_prompt": 0,
        "wrong_total": 0,
        "by_insert_prompt": {
            "with_insert": {"exec": 0, "match": 0, "nonvac": 0, "nonvac_match": 0},
            "schema_only": {"exec": 0, "match": 0, "nonvac": 0, "nonvac_match": 0},
        },
    }
    err_buckets = Counter()
    hidden_failures = []
    exact_false_negatives = []

    for i, pred in enumerate(preds):
        prompt, ref_from_test = split_text_example(test_rows[i]["text"])
        if normalize_sql(ref_from_test) != normalize_sql(pred["expected"]):
            raise ValueError(
                f"Alignment mismatch at row {i} in {pred_path}:\n"
                f"  test: {ref_from_test}\n  pred: {pred['expected']}"
            )

        ctx = extract_sql_context(prompt)
        has_insert = "INSERT INTO" in ctx.upper()
        if pred.get("verdict") == "WRONG":
            stats["wrong_total"] += 1
            if has_insert:
                stats["wrong_insert_prompt"] += 1

        if not is_select_query(ref_from_test):
            skips["non_select_gold"] += 1
            continue
        if "CREATE TABLE" not in ctx.upper():
            skips["no_create_table"] += 1
            continue

        conn = setup_db(ctx)
        if conn is None:
            skips["ddl_error"] += 1
            continue

        try:
            ok_gold, gold_res = run_query_with_timeout(conn, ref_from_test)
            if not ok_gold:
                skips["gold_exec_error"] += 1
                continue

            stats["gold_exec"] += 1
            nonvac = not is_vacuous_result(gold_res)
            if nonvac:
                stats["gold_nonvacuous"] += 1

            bucket = stats["by_insert_prompt"]["with_insert" if has_insert else "schema_only"]
            bucket["exec"] += 1
            if nonvac:
                bucket["nonvac"] += 1

            gen_sql = pred["generated"].strip()
            is_exact = normalize_sql(gen_sql) == normalize_sql(ref_from_test)
            if is_exact:
                stats["legacy_exact_on_exec"] += 1

            if not is_select_query(gen_sql):
                err_buckets["pred_not_select"] += 1
                continue

            ok_pred, pred_res = run_query_with_timeout(conn, gen_sql)
            if not ok_pred:
                err_type = str(pred_res).split(":", 1)[0]
                if "no such column" in str(pred_res).lower():
                    err_buckets["no_such_column"] += 1
                elif "no such table" in str(pred_res).lower():
                    err_buckets["no_such_table"] += 1
                elif "syntax error" in str(pred_res).lower():
                    err_buckets["syntax_error"] += 1
                else:
                    err_buckets[err_type] += 1
                if pred.get("verdict") == "SQL" and len(hidden_failures) < 5:
                    hidden_failures.append((ref_from_test, gen_sql, str(pred_res)))
                continue

            stats["pred_runs"] += 1
            order_sensitive = "order by" in normalize_sql(ref_from_test)
            if order_sensitive:
                matched = pred_res == gold_res
            else:
                matched = Counter(pred_res) == Counter(gold_res)

            if matched:
                stats["exec_match_all"] += 1
                bucket["match"] += 1
                if nonvac:
                    stats["exec_match_nonvacuous"] += 1
                    bucket["nonvac_match"] += 1
                if pred.get("verdict") == "SQL" and nonvac and len(exact_false_negatives) < 5:
                    exact_false_negatives.append((ref_from_test, gen_sql, len(gold_res)))
            else:
                err_buckets["wrong_result_set"] += 1
                if pred.get("verdict") == "SQL" and len(hidden_failures) < 5:
                    hidden_failures.append((ref_from_test, gen_sql, f"result mismatch (gold={gold_res[:2]}, pred={pred_res[:2]})"))
        finally:
            conn.close()

    stats["skips"] = dict(skips)
    stats["pred_errors"] = dict(err_buckets)
    stats["hidden_failures"] = hidden_failures
    stats["exact_false_negatives"] = exact_false_negatives
    return stats


def pct(num: int, den: int) -> str:
    return f"{(num / den * 100):.1f}%" if den else "n/a"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pred_files", nargs="+", type=Path)
    parser.add_argument("--test-data", type=Path, default=TEST_DATA)
    args = parser.parse_args()

    test_rows = [json.loads(line) for line in open(args.test_data)]

    for p in args.pred_files:
        s = evaluate_file(p, test_rows)
        ge, nv = s["gold_exec"], s["gold_nonvacuous"]
        print("=" * 68)
        print(f"FILE: {p}  (total={s['total']})")
        print("=" * 68)
        print(f"  Gold SQLite-executable SELECTs : {ge}/{s['total']} ({pct(ge, s['total'])})")
        print(f"  Non-vacuous gold results       : {nv}/{ge} ({pct(nv, ge)})")
        print(f"  Skipped breakdown              : {s['skips']}")
        print(f"  Legacy Exact (on gold-exec)    : {s['legacy_exact_on_exec']}/{ge} ({pct(s['legacy_exact_on_exec'], ge)})")
        print(f"  SQLite Runs (no error)         : {s['pred_runs']}/{ge} ({pct(s['pred_runs'], ge)})")
        print(f"  Exec Match (ALL gold-exec)     : {s['exec_match_all']}/{ge} ({pct(s['exec_match_all'], ge)})")
        print(f"  Exec Match (NON-VACUOUS gold)  : {s['exec_match_nonvacuous']}/{nv} ({pct(s['exec_match_nonvacuous'], nv)})")
        print(f"  Legacy WRONG w/ INSERT prompt  : {s['wrong_insert_prompt']}/{s['wrong_total']}")
        print(f"  Pred error buckets             : {s['pred_errors']}")
        for label, b in s["by_insert_prompt"].items():
            print(f"  [{label:11s}] all={b['match']}/{b['exec']} ({pct(b['match'], b['exec'])}) | non-vac={b['nonvac_match']}/{b['nonvac']} ({pct(b['nonvac_match'], b['nonvac'])})")

        if s["hidden_failures"]:
            print("\n  Sample hidden failures (legacy='SQL', SQLite=FAIL):")
            for gold, pred, reason in s["hidden_failures"]:
                print(f"    GOLD: {gold}")
                print(f"    PRED: {pred}")
                print(f"    WHY : {reason}\n")

        if s["exact_false_negatives"]:
            print("  Sample exact-match false negatives (legacy='SQL', SQLite non-vacuous=PASS):")
            for gold, pred, nrows in s["exact_false_negatives"]:
                print(f"    GOLD: {gold}")
                print(f"    PRED: {pred}  (matched {nrows} rows)\n")


if __name__ == "__main__":
    main()
